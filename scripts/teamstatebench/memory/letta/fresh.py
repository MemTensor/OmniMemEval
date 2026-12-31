"""Letta MemFS with validation errors returned as failed tools within the same budget."""

from pathlib import Path
import json, threading
import importlib.util

spec = importlib.util.spec_from_file_location("tsb_letta", Path(__file__).with_name("adapter.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

raw_chat = a.chat
local = threading.local()


def check_batch(tools, t):
    contents = {}
    for tool in tools:
        a.check_tool(tool, t.root, t.writing)
        if not t.writing:
            continue
        fn = tool["function"]
        args = json.loads(fn["arguments"])
        path = Path(args["file_path"])
        if path not in contents:
            contents[path] = path.read_text() if path.is_file() else ""
        if fn["name"] == "Write":
            contents[path] = args["content"]
        if fn["name"] == "Edit":
            contents[path] = contents[path].replace(
                args["old_string"], args["new_string"], -1 if args.get("replace_all") else 1
            )
        if len(contents[path]) > 20000 or contents[path].split(chr(10))[0] == "---":
            raise ValueError("MemFS content constraint")


def constrained_chat(body):
    t = local.t
    while True:
        result = raw_chat(body)
        choice = result["choices"][0]
        msg = choice["message"]
        tools = msg.get("tool_calls") or []
        try:
            check_batch(tools, t)
            return result
        except (ValueError, TypeError, KeyError) as exc:
            t.event(
                "denied",
                reason=type(exc).__name__,
                tools=[tool["function"]["name"] for tool in tools],
                usage=result.get("usage"),
                model=result.get("model"),
            )
            if t.calls >= a.MAX_TURNS:
                raise
            # No tool in a rejected batch was actually executed.
            notice = (
                f"Rejected whole tool batch. No files accessed. Only absolute paths "
                f"{t.root}/MEMORY.md and {t.root}/topic/MEMORY.md are allowed. "
                "Each file has a strict 20000-character limit. No frontmatter. Shorten or split large files. Topic is a short alphanumeric slug. "
                "No other files, including persona.md, human.md, or topic.md, are permitted."
            )
            body = dict(
                body,
                messages=body["messages"]
                + [dict(role="assistant", content=msg.get("content") or "", tool_calls=tools)]
                + [dict(role="tool", tool_call_id=tool["id"], content=notice) for tool in tools],
            )
            t.calls += 1


class FeedbackBridge(a.Bridge):
    def do_POST(self):
        local.t = self.server.group
        return super().do_POST()


a.chat = constrained_chat
a.Bridge = FeedbackBridge


class Restored(a.Timeline):
    def turn(self, text, writing):
        # Treat an unmodified tree as no change, even if the model claims SAVED.
        # Do not fabricate a write or permit access outside the original allowlist.
        before = self.git("rev-parse", "HEAD")
        try:
            return super().turn(text, writing)
        except RuntimeError as exc:
            if (
                writing
                and self.calls == a.MAX_TURNS
                and (
                    "tool turn budget exceeded" in str(exc)
                    or "MemFS content constraint" in str(exc)
                    or "unexpected MemFS path" in str(exc)
                )
            ):
                if self.git("status", "--porcelain"):
                    files = ["MEMORY.md"] + [
                        str(p.relative_to(self.root)) for p in self.root.glob("*/MEMORY.md")
                    ]
                    self.git("add", "--", *files)
                    self.git("commit", "-qm", "Record valid edits at Letta tool budget")
                self.event(
                    "budget_write",
                    writing=True,
                    calls=self.calls,
                    before=before,
                    after=self.git("rev-parse", "HEAD"),
                )
                return "BUDGET_EXHAUSTED"
            if not (
                writing
                and str(exc).startswith("Letta did not confirm a usable turn")
                and not self.error
                and self.git("rev-parse", "HEAD") == before
                and not self.git("status", "--porcelain")
            ):
                raise
            last = json.loads((self.home / "events.jsonl").read_text().splitlines()[-1])
            if last["action"] != "invalid_turn" or last["changed"] or last["answer_chars"] <= 0:
                raise
            self.event("write_no_change", writing=True, before=before, after=before, calls=self.calls)
            return "NO_CHANGE"


a.Timeline = Restored


def create(**kwargs):
    return a.Letta()
