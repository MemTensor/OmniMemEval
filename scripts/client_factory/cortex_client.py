"""Cortex memory adapter.

Cortex (https://github.com/0ryant/cortex-releases) is a local, governed memory program. It has no writer model:
messages are stored as they were said and found again by word search, meaning search (a local Ollama embedding model)
and Cortex's ranking of sessions. This adapter drives the ordinary ``cortex`` command line.

- ``add`` stores one session as two public documents: the user's own messages, and the assistant's replies.
- ``search`` asks Cortex for one pack from each (``cortex object context-pack``) and returns both, in time order.
- With ``CORTEX_BRIEFER=claude`` Claude Code then reads the packs, may ask Cortex for up to three more searches, and writes
  the notes that the answer model gets. Its notes can contain a likely answer. This must be disclosed with a result.

Environment:
    CORTEX_PROGRAM          path of the cortex program (required)
    CORTEX_WORK_DIR         folder for this run's own stores (required; never the user's store)
    CORTEX_EMBED_URL        Ollama address, default http://127.0.0.1:11434; empty = word search only
    CORTEX_EMBED_AT         add (default), or search: the vectors are made once, before the first search of a user
    CORTEX_EMBED_MODEL      default nomic-embed-text (768 numbers)
    CORTEX_USER_CHARS       size of the pack of user messages, default 24000
    CORTEX_REPLY_CHARS      size of the pack of assistant replies, default 8000
    CORTEX_PART_BYTES       a longer user message is stored in parts of this size, for the embedding model, default 5000
    CORTEX_DOC_MESSAGES     a session with more messages is stored as several documents of this many messages; default 0 = one document
    CORTEX_LOOK_CHARS       size of the two packs of each extra search that the briefer asks for, default 8000,6000
    CORTEX_BRIEFER          empty, or claude
    CORTEX_BRIEFER_MODE     notes (default): the harness's answer model answers from Claude's notes; answer: Claude's own answer is the answer;
                            profile: notes on what fits this user, for a request that wants a personal reply
    CORTEX_BRIEFER_MODEL    default opus
"""
import hashlib, json, os, re, shutil, subprocess, threading
from pathlib import Path

QUIET = {"creationflags": 0x08000000} if os.name == "nt" else {}
_locks, _guard = {}, threading.Lock()
_RAW = {i: f"\\u{i:04x}" for i in (*range(0x7F, 0xA0), 0xFEFF)}  # Cortex refuses a file with these characters as they are; as JSON escapes they stay the same text.


def _name(text):
    return hashlib.sha256(str(text).encode()).hexdigest()[:16]


def _parts(text, limit):
    """Cortex takes passages of up to 65,536 bytes, and nomic-embed-text reads 2,048 tokens. A longer message is stored in parts, cut at line ends where possible."""
    if not text.strip():
        return []
    if len(text.encode()) <= limit:
        return [("", text)]
    pieces, now = [], ""
    for line in text.splitlines(keepends=True):
        while line:
            room = limit - len(now.encode())
            piece = line if len(line.encode()) <= limit else line.encode()[:limit].decode("utf-8", "ignore")
            if now and len(piece.encode()) > room:
                pieces.append(now)
                now = ""
                continue
            now, line = now + piece, line[len(piece):]
    return [(f", part {n}", p) for n, p in enumerate([*pieces, now], 1) if p.strip()]


class CortexClient:
    def __init__(self):
        self.program = os.environ["CORTEX_PROGRAM"]
        self.root = Path(os.environ["CORTEX_WORK_DIR"]).resolve()
        self.url = os.environ.get("CORTEX_EMBED_URL", "http://127.0.0.1:11434").strip()
        self.model = os.environ.get("CORTEX_EMBED_MODEL", "nomic-embed-text")
        self.user_chars = int(os.environ.get("CORTEX_USER_CHARS", "24000"))
        self.reply_chars = int(os.environ.get("CORTEX_REPLY_CHARS", "8000"))
        self.embed_at = os.environ.get("CORTEX_EMBED_AT", "add").strip().lower()
        self.part_bytes = int(os.environ.get("CORTEX_PART_BYTES", "5000"))
        self.doc_messages = int(os.environ.get("CORTEX_DOC_MESSAGES", "0"))
        self.look = [int(n) for n in os.environ.get("CORTEX_LOOK_CHARS", "8000,6000").split(",")]
        self.mode = os.environ.get("CORTEX_BRIEFER_MODE", "notes").strip().lower()
        self.briefer = os.environ.get("CORTEX_BRIEFER", "").strip().lower()

    def place(self, user_id):
        return self.root / _name(user_id)

    def lock(self, user_id):
        with _guard:
            return _locks.setdefault(str(user_id), threading.Lock())

    def run(self, place, *words):
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("CORTEX") and not k.upper().endswith(("API_KEY", "_TOKEN"))}
        env |= {"CORTEX_DATA_DIR": str(place / "data"), "CORTEX_CONFIG": str(place / "cortex.toml"), "XDG_DATA_HOME": str(place / "x"), "XDG_CONFIG_HOME": str(place / "c")}
        got = subprocess.run([self.program, "--json", *map(str, words)], env=env, cwd=place, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=1800, **QUIET)
        if got.returncode:
            raise RuntimeError(f"cortex {' '.join(map(str, words[:2]))} ended with {got.returncode}: {(got.stdout + got.stderr)[-400:]}")
        return json.loads(got.stdout)["report"]

    def add(self, messages, user_id, session_key=None, **_kw):
        place = self.place(user_id)
        with self.lock(user_id):
            if not (place / "cortex.toml").exists():
                place.mkdir(parents=True, exist_ok=True)
                text = f'[embeddings]\nbackend = "ollama"\n[embeddings.ollama]\nendpoint = "{self.url}"\nmodel = "{self.model}"\ndim = 768\ntimeout_ms = 600000\n' if self.url else ""
                (place / "cortex.toml").write_text(text, encoding="utf-8")
                self.run(place, "init")
            name = _name(session_key if session_key is not None else len(list(place.glob("*-user.jsonl"))))
            numbered = list(enumerate(messages, 1))
            size = self.doc_messages or len(numbered) or 1
            for start in range(0, len(numbered), size):
                doc = name if size >= len(numbered) else f"{name}-{start // size + 1:04}"
                for kind in ("user", "assistant"):
                    lines = [{"date": m.get("chat_time"), "role": m["role"], "text": f"[message {i}{part}] {text}"} for i, m in numbered[start:start + size] if m["role"] == kind for part, text in _parts(str(m.get("content") or ""), self.part_bytes if kind == "user" else 40000)]
                    file, stored = place / f"{doc}-{kind}.jsonl", place / f"{doc}-{kind}.stored"
                    if not lines or stored.exists():
                        continue
                    file.write_text("".join(json.dumps(l, ensure_ascii=False).translate(_RAW) + "\n" for l in lines), encoding="utf-8", newline="\n")
                    self.run(place, "object", "add", "--workspace-id", kind, "--file", file, "--sensitivity", "public")
                    stored.touch()  # A session that stopped halfway goes on here, and is not stored twice.
                    (place / "embedded").unlink(missing_ok=True)
            if self.embed_at == "add":
                self.embed(place)
        return {"messages": len(messages)}

    def embed(self, place):
        """Cortex ranks by meaning only what the user said; replies are found by their words."""
        if self.url and not (place / "embedded").exists():
            self.run(place, "object", "embed", "--workspace-id", "user")
            (place / "embedded").touch()

    def pack(self, place, kind, query, size, day=None):
        words = ["object", "context-pack", "--workspace-id", kind, "--query", query.strip()[:4000], "--session-rank", "--compact", "--max-context-chars", size]
        words += ["--asked-on", day] if day else []
        got = self.run(place, *words, *(["--semantic"] if self.url and kind == "user" else []))
        if self.url and kind == "user" and not got["search_mode"].endswith("semantic") and "the question is about an assistant's reply" not in str(got.get("note")):
            raise RuntimeError(f"cortex: no meaning search: {got.get('note')}")
        return got["context"]

    def packs(self, place, query, user_chars, reply_chars, day=None):
        user = self.pack(place, "user", query, user_chars, day)
        reply = self.pack(place, "assistant", query, reply_chars, day) if reply_chars else ""
        return ("## What the user said (their own messages, oldest first)\n" + (user or "(nothing found)")
                + ("\n\n## What the assistant replied (parts, oldest first)\n" + reply if reply else ""))

    def search(self, query, user_id, top_k=20, question_date=None, **_kw):
        place = self.place(user_id)
        if not (place / "cortex.toml").exists():
            return []
        with self.lock(user_id):
            self.embed(place)
        day = re.match(r"\d{4}[-/]\d\d[-/]\d\d", str(question_date or ""))
        day = day and day[0].replace("/", "-")
        found = self.packs(place, query, self.user_chars, self.reply_chars, day)
        if self.briefer == "claude":
            from .cortex_briefer import brief
            text = brief(query, found, lambda q: self.packs(place, q, *self.look, day), self.root, question_date, self.mode)
            return {"answer": text.rsplit("ANSWER:", 1)[1].strip(), "context": text} if self.mode == "answer" else [text]
        return [found]

    def delete(self, user_id):
        """Removes this user's store. A store that is not there is fine. One that cannot be removed is an error:
        a later run must not find data that was reported as deleted."""
        place = self.place(user_id)
        with self.lock(user_id):
            try:
                shutil.rmtree(place)
            except FileNotFoundError:
                pass  # never stored, deleted before, or a file went while the folder was read: the check below decides
            if place.exists():
                raise OSError(f"cortex: the store of {user_id} could not be deleted: {place} is still there")
        return {"deleted": str(user_id)}
