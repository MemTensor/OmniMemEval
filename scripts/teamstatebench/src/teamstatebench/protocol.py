"""评测协议：怎么把一段会话写成消息、怎么把检索结果注入任务、怎么分批写入。

Evaluated agents run one session per slot. Every message written to memory comes from those
sessions: the user's words, the agent's replies, and — in the default "full session" setting —
each tool call (`[终端] $ <cmd>`) and each tool return (`[输出]... [退出码] N`) as its own
message, in the order they happened. Reasoning is never written.

These functions are pure: no docker, no network. `teamstatebench.runner` calls them so that every
memory system receives byte-identical input.
"""

from __future__ import annotations

USER_MAX = 3000        # characters kept per message (MEM_ITEMMAX)
CHUNK = 6000           # a long agent message is cut at line boundaries into chunks of this size first
BATCH = 24000          # characters per write call; longer sessions are split into <sid>-p0, -p1, ...
QUERY_MAX = 1500       # characters of the task prompt sent to the memory system


# ───────────────────────────── headers ─────────────────────────────
def user_header(date: str, name: str, member: str) -> str:
    """`[2026-03-02] Alex (maintainer) told their coding agent: `"""
    who = "maintainer" if member == "A" else "team member"
    return f"[{date}] {name} ({who}) told their coding agent: "



# ───────────────────────────── session -> messages ─────────────────────────────
def _cut(t: str, max_chars: int) -> str:
    if max_chars and len(t) > max_chars:
        return t[:max_chars] + "\n…（后略 %d 字符）" % (len(t) - max_chars)
    return t


def _chunks(s: str, n: int = CHUNK) -> list[str]:
    """Cut at line boundaries only; never drops text."""
    if len(s) <= n:
        return [s]
    out, cur = [], ""
    for line in s.splitlines(keepends=True):
        while len(line) > n:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:n])
            line = line[n:]
        if len(cur) + len(line) > n:
            out.append(cur)
            cur = ""
        cur += line
    if cur:
        out.append(cur)
    return out


def render_event(ev: dict) -> list[tuple[str, str]]:
    """One stored event -> the assistant messages it produces.

    Events are the exported `events` field of a session turn:
      {"type": "assistant_message", "text"}
      {"type": "tool_call", "command", "output", "exit_code"}
      {"type": "file_change", "changes": [{"kind", "path"}]}
      {"type": "error", "text"}
    """
    t = ev.get("type")
    if t == "assistant_message":
        return [("assistant", c) for c in _chunks(ev.get("text") or "") if c.strip()]
    if t == "tool_call":
        # A tool call and its return are two separate messages (each truncated on its own).
        return [("assistant", "[终端] $ " + (ev.get("command") or "")),
                ("assistant", "[输出]\n%s\n[退出码] %s" % (ev.get("output") or "", ev.get("exit_code")))]
    if t == "file_change":
        return [("assistant", "[改了文件] " + ", ".join(f"{c.get('kind', '?')} {c.get('path', '?')}" for c in ev.get("changes") or []))]
    if t == "error":
        return [("assistant", "[错误] " + (ev.get("text") or ""))]
    return []


def session_messages(slot: dict, max_chars: int = USER_MAX) -> list[tuple[str, str]]:
    """A frozen session (one slot) -> [(role, content), ...], in the order things happened.

    slot = {"date", "member", "name", "turns": [{"user", "events"}...]}
    """
    if "background_id" in slot and not slot.get("turns"):
        raise ValueError("Unresolved developer session. Use teamstatebench.data.load or load_class.")
    msgs: list[tuple[str, str]] = []

    def put(role: str, text: str) -> None:
        msgs.append((role, _cut(text, max_chars)))

    for turn in slot.get("turns", []):
        put("user", user_header(slot["date"], slot["name"], slot["member"]) + turn["user"])
        for ev in turn.get("events") or []:
            for role, text in render_event(ev):
                if text.strip():
                    put(role, text)
    return msgs


def files_tail(files: list[str]) -> str:
    """Files changed in a repository copy, appended to the last message."""
    return (chr(10) + "Files changed: " + ", ".join(files[:12])) if files else ""


def outcome_tail(outcome: dict) -> str:
    """What was left in the snapshot workspace (branch, last commit, changed files)."""
    return (f"\n[Left in the repository at the end of the session] branch: {outcome['branch']}; "
            f"last commit message:\n{outcome['commit']}\nfiles changed: {', '.join(outcome['files'][:12])}")


def with_tail(msgs: list[tuple[str, str]], tail: str) -> list[tuple[str, str]]:
    if tail and msgs:
        msgs[-1] = (msgs[-1][0], msgs[-1][1] + tail)
    return msgs


def batches(msgs: list[tuple[str, str]], size: int = BATCH) -> list[list[tuple[str, str]]]:
    """Split a session for writing: a batch is a prefix of the message list whose characters
    (sum of len(content), the role labels not counted) stay under `size`."""
    out, cur, n = [], [], 0
    for role, text in msgs:
        if cur and n + len(text) > size:
            out.append(cur)
            cur, n = [], 0
        cur.append((role, text))
        n += len(text)
    if cur:
        out.append(cur)
    return out


def write_units(session_id: str, msgs: list[tuple[str, str]], size: int = BATCH) -> list[tuple[str, list[tuple[str, str]]]]:
    """(session_id, batch) pairs. One batch keeps the session id; several become <sid>-p0, <sid>-p1, ..."""
    bs = batches(msgs, size)
    if len(bs) == 1:
        return [(session_id, bs[0])]
    return [(f"{session_id}-p{k}", b) for k, b in enumerate(bs)]


# ───────────────────────────── retrieval -> task message ─────────────────────────────
def query_text(task_prompt: str) -> str:
    return task_prompt[:QUERY_MAX]


ORACLE_INSTRUCTION = ('The following team state is authoritative and up to date. '
               'Follow all applicable team conventions and decisions when completing the task.')


def inject_block(text: str, *, oracle: bool = False) -> str:
    """The exact wrapper around whatever the memory system returned; empty answer -> no block."""
    if oracle:
        if not text:
            raise ValueError("The Oracle control requires a nonempty team state.")
        return f"{ORACLE_INSTRUCTION}\n<team_memory>\n{text}\n</team_memory>\n\n"
    if not text:
        return ""
    return ("Before you start, here is what the team's shared memory returned for this task (retrieved automatically from "
            "earlier sessions of team members; it can be incomplete, and not everything in it need apply to you):\n"
            f"<team_memory>\n{text}\n</team_memory>\n\n")


REPO_ENV = ("\n\n(Environment: the project is in /workspace/team/{repo}; run tests from there with `python -m pytest <path>`. "
            "Add tests for what you build. Don't commit. Follow the team's current conventions for this repository.)")

TEST_CMD = {"django": "python tests/runtests.py <test_label>", "sympy": "bin/test <path>"}
SNAPSHOT_ENV = ("\n\n(Environment: the project checkout is in /testbed and its Python environment is already active; run tests with "
                "`{cmd}`. When the work is done, commit it with git, and end your reply with the pull request text in this form:\n"
                "PR TITLE: <title>\nPR DESCRIPTION:\n<description>")


def task_message(workspace: str, repo: str, name: str, task_prompt: str, inject: str = "", *, oracle: bool = False) -> str:
    """What the agent receives: optional memory block, then `I'm <name>. <task>` and the environment note."""
    if workspace == "repo":
        note = REPO_ENV.format(repo=repo)
    elif workspace == "work":
        note = ("\n\n(Environment: the team's shared folder is /workspace/team. Work directly there using CSV and "
                "Markdown. Follow the team's current decisions, even where older drafts differ. No git or external "
                "delivery. End your reply with the handoff note in this plain-text format.)"
                "\nPR TITLE: <title>\nPR DESCRIPTION:\n<description>")
    elif workspace == "db":
        note = ""                      # the DB task prompt itself explains the `dbq` client
    else:
        cmd = TEST_CMD.get(repo, "python -m pytest <path>")
        note = SNAPSHOT_ENV.format(cmd=cmd) + " Follow the team's current conventions for this repository.)"
    return inject_block(inject, oracle=oracle) + f"I'm {name}. " + task_prompt + note
