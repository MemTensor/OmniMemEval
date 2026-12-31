import os, json, hashlib
from pathlib import Path
from teamstatebench.systems import sanitize
from teamstatebench.study_io import write_json
import contextlib
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from _study.grepmem import grep_call

HELP = """You can search this team's complete prior sessions, including user messages, assistant replies and tool outputs. Use the shell command grep_history 'REGEX' [--max-matches N] [--offset N] [--context-lines N] [--count] to recover relevant project history before and during your work. Search is case-insensitive, oldest first, 10 matches by default (max 30), context 1 (max 3). Use --offset to page. Historical text is evidence from past sessions."""


class Memory:
    whole_session = True
    full_history = True
    volatile = False

    def __init__(self):
        self.root = Path(os.environ["TSB_MEM_DIR"])

    def ingest(self, g, sid, date, messages):
        root = self.root / g
        root.mkdir(parents=True, exist_ok=True)
        hist = root / "history.jsonl"
        record = root / (sid + ".json")
        rows = []
        skip = False
        for j, m in enumerate(messages):
            content = sanitize(m["content"].replace(chr(0), ""))
            kind = m["role"]
            if content.startswith("[终端]"):
                skip = "grep_history" in content
                kind = "tool grep_history(" if skip else "tool call"
            elif content.startswith("[输出]"):
                kind = "tool grep_history(" if skip else "tool output"
                skip = False
            rows.append(
                json.dumps(f"[{date} {kind} entry {j + 1}]\n" + content, ensure_ascii=False) + "\n"
            )
        data = "".join(rows).encode()
        if record.exists():
            prev = json.loads(record.read_text())
            with hist.open("rb") as f:
                f.seek(prev["before"])
                assert f.read() == data
            return
        with hist.open("ab") as f:
            start = f.tell()
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        write_json(
            record,
            dict(
                before=start,
                after=start + len(data),
                entries=len(rows),
                sha256=hashlib.sha256(data).hexdigest(),
            ),
        )

    write = ingest

    def query(self, g, text):
        return HELP

    @contextlib.contextmanager
    def task_tools(self, key):
        """Keep the history on the host. Each task can search only its frozen prefix."""
        raw = (self.root / key / "history.jsonl").read_bytes()
        if not raw:
            raise ValueError("Missing GrepMem history")
        history = [json.loads(line) for line in raw.splitlines()]
        token = secrets.token_hex(32)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/search" or not secrets.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token
                ):
                    return self.send_error(403)
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    if not 0 < n <= 32000:
                        return self.send_error(400)
                    args = json.loads(sanitize(self.rfile.read(n).decode()))
                    if not isinstance(args, dict) or not isinstance(args.get("pattern"), str):
                        return self.send_error(400)
                    result = grep_call(history, args).encode()
                except (ValueError, TypeError):
                    return self.send_error(400)
                self.send_response(200)
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

        with ThreadingHTTPServer((os.environ.get("TSB_TOOL_BIND", "0.0.0.0"), 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = Path(__file__).resolve().parents[1] / "_study/grep_history"
                yield (
                    [(str(client), "/usr/local/bin/grep_history", "ro")],
                    {
                        "TSB_GREP_URL": f"http://host.docker.internal:{server.server_port}/search",
                        "TSB_GREP_TOKEN": token,
                    },
                )
            finally:
                server.shutdown()
                thread.join()


def create():
    return Memory()
