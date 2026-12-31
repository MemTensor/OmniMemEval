"""Counterparts, in-process through its bun bridge, one local store per user.

Counterparts (npm ``counterparts``) is a memory layer for Claude. It does not
index raw turns: at ``add`` an LLM writer reads each session once and writes
memories (each dated, with its status and source session) and a journal
chapter, through the product's own deposit road; every memory is embedded by
the package's local static embedder (potion-base-8M). ``search`` is the
product's own ``recall`` tool in ``facts`` mode, called in process with no
LLM (but see LongMemEval below), on a fresh copy of the user's store (recall writes bookkeeping, so one
search never changes the next), with the clock at the day after the latest
session. It returns the tool's rendered answer text: one numbered entry per
memory with its dates, status and the memory itself, paged 10 at a time
until ``top_k`` entries are in.

The TypeScript side lives in a bridge checkout (``COUNTERPARTS_BRIDGE``):
``bun src/bridge.ts add|search|delete --dir <state>/<user>``. Each call is one
short subprocess.

LoCoMo uses one store per conversation (every session once, under the
speaker A user id) and one search per question, like the other shared-store
backends.

BEAM (``COUNTERPARTS_WRITER=beam``) uses one store per conversation too: each
BEAM session (a batch of user/assistant turns, dated by its time_anchor) is
one ``add`` under its own session key, read by the bridge's BEAM writer (one
user with an assistant) as one day, in parts of 24,000 characters.

LongMemEval (``COUNTERPARTS_WRITER=lme``) uses one store per question: its
haystack sessions go in time order (``lme_ingestion.py`` and ``lme_streaming.py`` sort
them for this client), each one ``add`` at its own haystack date, read by the BEAM writer
(the same prompt) as one session of that day. ``search`` passes the
question's ``question_date`` to the bridge as the clock. With
``COUNTERPARTS_SEARCH_AGAIN`` set, the bridge also lets a Claude model read
that first result and ask recall a few more questions, once.

User ids name store directories, so only ids made of lowercase letters,
digits, ``_``, ``.`` and ``-`` (starting with a letter or digit, not
ending with ``.``) are accepted, and each id is its own directory, unchanged. Any other id is
refused before the bridge is called: no two accepted ids can share a store,
even on a case-insensitive filesystem, and ``delete`` removes exactly one.

Configurable env vars:
    COUNTERPARTS_BRIDGE            - the bridge checkout (required; never modified)
    COUNTERPARTS_STATE_DIR         - root for per-user stores (required)
    COUNTERPARTS_WRITER            - locomo (default: two friends, one call per
                                     session), beam (a user and an assistant) or
                                     lme (LongMemEval: beam's writer, one call per
                                     session); read by the bridge
    COUNTERPARTS_BUN               - the bun binary (default: bun on PATH)
    COUNTERPARTS_WRITER_MODEL      - the writer (default claude-haiku-5-5)
    COUNTERPARTS_WRITER_TRANSPORT  - claude-p (Claude Code print mode, a Claude
                                     subscription) or api (ANTHROPIC_API_KEY)
    COUNTERPARTS_TIMEOUT           - seconds per bridge call (default 900)
"""

import json
import os
import re
import shutil
import subprocess

from .base_client import env_float, env_str, require_env


_USER_ID = re.compile(r"[a-z0-9](?:[a-z0-9_.-]{0,198}[a-z0-9_-])?")


def _safe_user(user_id):
    """The store directory name for ``user_id``: the id itself, or ValueError.
    Lowercase-only and unchanged, so distinct accepted ids never share a
    directory (no character mapping, no case folding)."""
    name = str(user_id)
    if not _USER_ID.fullmatch(name):
        raise ValueError(
            f"unsupported user_id {user_id!r}: use lowercase letters, digits, '_', '.', '-'")
    return name


class CounterpartsClient:
    def __init__(self):
        self._bridge = require_env("COUNTERPARTS_BRIDGE")
        self._state = require_env("COUNTERPARTS_STATE_DIR")
        self._bun = env_str("COUNTERPARTS_BUN", "") or shutil.which("bun") or "bun"
        self._timeout = env_float("COUNTERPARTS_TIMEOUT", 900.0, min_value=1)
        os.makedirs(self._state, exist_ok=True)

    def _dir(self, user_id):
        return os.path.join(self._state, _safe_user(user_id))

    def _call(self, command, user_id, payload=None, extra=()):
        args = [self._bun, "src/bridge.ts", command, "--dir", self._dir(user_id), *extra]
        proc = subprocess.run(
            args,
            cwd=self._bridge,
            input=json.dumps(payload) if payload is not None else "",
            capture_output=True,
            text=True,
            timeout=self._timeout,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError(f"counterparts {command} failed ({proc.returncode}): {' | '.join(tail)}")
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(f"counterparts {command} returned nothing")
        return json.loads(lines[-1])

    def add(self, messages, user_id, speakers=None, session_key=None, chat_time=None, **kwargs):
        """Write one session. ``messages`` carry ``name`` and ``content``
        ("Name: text", as LoCoMo ingestion builds them) and optionally
        ``image_caption``; ``speakers`` is (speaker_a, speaker_b)."""
        if not messages:
            return None
        turns = []
        for m in messages:
            name = m.get("name") or m.get("role") or "user"
            text = m["content"]
            if text.startswith(f"{name}: "):
                text = text[len(name) + 2:]
            turn = {"speaker": name, "text": text}
            if m.get("image_caption"):
                turn["blip_caption"] = m["image_caption"]
            turns.append(turn)
        if speakers is None:
            names = list(dict.fromkeys(t["speaker"] for t in turns))
            speakers = (names + ["user", "assistant"])[:2]
        payload = {
            "speaker_a": speakers[0],
            "speaker_b": speakers[1],
            "session_key": session_key or "session_0",
            "chat_time": chat_time or messages[0].get("chat_time"),
            "turns": turns,
        }
        return self._call("add", user_id, payload)

    def search(self, query, user_id, top_k=20, question_date=None, **kwargs):
        payload = {"query": query}
        if question_date and os.getenv("COUNTERPARTS_WRITER", "locomo") == "lme":
            payload["question_date"] = str(question_date)
        result = self._call("search", user_id, payload, ("--top-k", str(int(top_k))))
        return result.get("text", "")

    def delete(self, user_id):
        self._call("delete", user_id)
