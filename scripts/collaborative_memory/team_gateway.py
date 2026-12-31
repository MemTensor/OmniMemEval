"""A temporary Responses gateway for one TeamStateBench task in Docker."""

from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import runpy
import secrets
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1] / "teamstatebench"
MODEL = "qwen3.8-flash"
ROUTE = "/v1/responses"
proxy = runpy.run_path(str(ROOT / "environments/gateway_proxy.py"))
proxy["ALLOWED"].clear()
proxy["ALLOWED"][ROUTE] = {MODEL}


class TaskHandler(proxy["Handler"]):
    """Keep the upstream handler's authentication, sanitization and streaming."""

    def do_GET(self):
        self.send_error(405)

    def forward(self, path, body, meter=None):
        if self.path != ROUTE or path != ROUTE:
            return self.send_error(404)
        payload = json.loads(body)
        if payload.get("stream") is not True:
            return self.send_error(400)
        if self.server.disable_thinking:
            payload["enable_thinking"] = False
            body = json.dumps(payload, ensure_ascii=False).encode()
        # Observe only the presence of the actual recalled context on the wire.
        expected = self.server.audit.expected
        if expected and any(
            part.get("text", "").find(expected) >= 0
            for item in payload.get("input", []) if item.get("role") == "user"
            for part in item.get("content", []) if isinstance(part, dict)
        ):
            self.server.audit.injected = True
        super().forward(path, body)


class ObservedReply:
    """Read SSE lines from arbitrary chunks without storing model inputs or outputs."""

    def __init__(self, reply, row):
        self.reply, self.row = reply, row
        self.headers = reply.headers
        self.buffer = b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.reply.close()

    def getcode(self):
        return self.reply.getcode()

    def read(self, size):
        chunk = self.reply.read1(size)
        self.buffer += chunk or b"\n"
        lines = self.buffer.split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if not line.startswith(b"data:") or b'"response.completed"' not in line:
                continue
            event = json.loads(line[5:])
            if event.get("type") != "response.completed":
                continue
            response = event["response"]
            usage = response.get("usage") or {}
            self.row.update(model=response.get("model"), input_tokens=usage.get("input_tokens"),
                            output_tokens=usage.get("output_tokens"))
        return chunk


class Audit:
    def __init__(self, client):
        self.client = client
        self.rows = []
        self.expected = None
        self.injected = False

    def expect_memory(self, text):
        self.expected = proxy["sanitize"](f"<team_memory>\n{text}\n</team_memory>")

    def open(self, *args, **kwargs):
        reply = self.client.open(*args, **kwargs)
        row = {}
        self.rows.append(row)
        return ObservedReply(reply, row)

    def totals(self):
        if not self.injected:
            raise ValueError("No matching team memory in the task model input")
        if not self.rows or any(row.get("model") != MODEL for row in self.rows):
            raise ValueError("Missing or unexpected model in Responses completion")
        totals = {"calls": len(self.rows), "model": MODEL}
        for field in ("input_tokens", "output_tokens"):
            values = [row.get(field) for row in self.rows]
            if any(type(value) is not int or value < 0 for value in values) or not sum(values):
                raise ValueError(f"Missing or invalid Responses {field}")
            totals[field] = sum(values)
        return totals


@contextmanager
def gateway(base, key, host, *, disable_thinking=False, bind="127.0.0.1"):
    """Use an ephemeral container token. The provider key stays on the host."""
    url = urlsplit(base)
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or not key.strip() or not base.rstrip("/").endswith("/v1")
            or not (url.scheme == "https" or (url.scheme == "http"
                    and url.hostname in {"127.0.0.1", "localhost", "::1"}))):
        raise ValueError("Expected OPENAI_API_BASE ending in /v1 and OPENAI_API_KEY")
    if host not in {"host.lima.internal", "host.docker.internal", "localhost"}:
        if not ipaddress.IPv4Address(host).is_private:
            raise ValueError("Expected a Docker host address on a private network")
    if not ipaddress.IPv4Address(bind).is_private or bind == "0.0.0.0":
        raise ValueError("Bind to loopback or a private Docker bridge")
    token = secrets.token_urlsafe(32)
    upstream = (base.rstrip("/").removesuffix("/v1"), key)
    with proxy["gateway"]((bind, 0), upstream, {}, token=token, limit=1) as server:
        server.RequestHandlerClass = TaskHandler
        server.disable_thinking = disable_thinking
        audit = server.audit = server.client = Audit(server.client)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = {"GATEWAY_TOKEN": token, "TSB_MANAGED_GATEWAY": "1"}
        previous = {k: os.getenv(k) for k in env}
        try:
            os.environ.update(env)
            yield f"http://{host}:{server.server_port}/v1", audit
        finally:
            for k, value in previous.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value
            server.shutdown()
            thread.join()
