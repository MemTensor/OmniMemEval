"""Host-side OpenAI proxy. Use --paper for the study's model routing and chat options.

UPSTREAM_BASE_URL and UPSTREAM_API_KEY stay on the host. Restrict access to the
Docker bridge and loopback. No request bodies or authorization headers are logged.
"""
import argparse
import hmac
import http.client
import http.server
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

src = str(Path(__file__).resolve().parents[1] / "src")
if src not in sys.path:
    sys.path.insert(0, src)
from teamstatebench.config import CONFIGS, MEMORY, MEMORY_MODEL, EMBEDDING
from teamstatebench.systems import sanitize
from teamstatebench.usage import ReplyUsage

ALLOWED = {"/v1/responses": {spec.model for spec in CONFIGS.values()},
           "/v1/chat/completions": {MEMORY_MODEL}, "/v1/embeddings": {EMBEDDING}}


def prepare(path, body):
    """Apply the study gateway's transforms without changing the task prompt."""
    route = path.removeprefix("/rag")
    request = json.loads(body)
    if not isinstance(request, dict) or request.get("model") not in ALLOWED.get(route, set()):
        raise ValueError("Unsupported model or endpoint")
    if route == "/v1/chat/completions":
        if request["model"] == MEMORY_MODEL:
            if path.startswith("/rag/") and "max_completion_tokens" in request:
                request["max_tokens"] = request.pop("max_completion_tokens")
            request["thinking"] = {"type": "disabled"}
        if request.get("stream"):
            request["stream_options"] = {"include_usage": True}
    if route == "/v1/embeddings" and request["model"] == "text-embedding-3-large":
        # The supplied indexes use the same width as the paper encoder.
        request.setdefault("dimensions", MEMORY["embedding_dimensions"])
    if route == "/v1/responses":
        def clean(item):
            if isinstance(item, dict):
                return {clean(k): clean(v) for k, v in item.items()}
            if isinstance(item, list):
                return [clean(v) for v in item]
            return sanitize(item) if isinstance(item, str) else item

        request = clean(request)
    return route, json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def authorized(self):
        token = getattr(self.server, "token", "")
        if not token or hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                            ("Bearer " + token).encode()):
            return True
        self.send_error(401)
        return False

    def do_GET(self):
        if self.path == "/health":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self.authorized():
            return
        if self.server.paper and self.path not in ("/v1/models", "/rag/v1/models"):
            return self.send_error(404)
        self.forward(self.path.removeprefix("/rag"), None)

    def do_POST(self):
        if not self.authorized():
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 256 * 1024 * 1024:
                return self.send_error(400)
            body = self.rfile.read(n)
            path = self.path
            if self.server.paper:
                path, body = prepare(path, body)
        except (ValueError, TypeError):
            return self.send_error(400)
        meter = self.server.meter
        if meter is None or path not in ("/v1/chat/completions", "/v1/embeddings"):
            return self.forward(path, body)
        try:
            self.forward(path, body, meter)
        finally:
            meter.record(path, self.counter.finish() if self.counter else None)
            self.counter = None

    def forward(self, path, body, meter=None):
        self.counter = None
        upstream, key = self.server.routes.get(path, self.server.default)
        headers = {k: v for k, v in self.headers.items() if k.lower() in
                   ("content-type", "accept", "user-agent", "openai-beta", "session_id")}
        headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(upstream + path, data=body, headers=headers, method=self.command)
        with self.server.capacity:
            attempts = 4 if self.server.paper else 12
            for i in range(attempts):
                try:
                    resp = self.server.client.open(request, timeout=540 if self.server.paper else 900)
                    break
                except urllib.error.HTTPError as exc:
                    transient = (exc.code in (408, 429, 500, 502, 503, 504, 529) if self.server.paper
                                 else exc.code == 429 or exc.code >= 500)
                    if i == attempts - 1 or not transient:
                        resp = exc
                        break
                    exc.close()
                    time.sleep(3 * 2**i if self.server.paper else min(90, 6 * (i + 1)))
                except (OSError, http.client.HTTPException):
                    if i == attempts - 1:
                        return self.send_error(502)
                    time.sleep(2**i if self.server.paper else min(60, 5 * (i + 1)))
            with resp:
                if meter and 200 <= resp.getcode() < 300:
                    self.counter = ReplyUsage("text/event-stream" in resp.headers.get("Content-Type", ""))
                self.send_response(resp.getcode())
                for k, v in resp.headers.items():
                    if k.lower() in ("content-type", "cache-control", "retry-after", "x-request-id"):
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    read = getattr(resp, "read1", resp.read)
                    while chunk := read(65536):
                        self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                        self.wfile.flush()
                        if self.counter:
                            self.counter.feed(chunk)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (OSError, http.client.HTTPException):
                    self.close_connection = True


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


def upstream(prefix):
    return (os.environ[prefix + "_BASE_URL"].rstrip("/").removesuffix("/v1"),
            os.environ[prefix + "_API_KEY"])


def gateway(address, default, routes, *, paper=True, limit=16, token=""):
    server = Server(address, Handler)
    server.meter = None
    server.paper = paper
    server.client = urllib.request.build_opener(NoRedirect())
    server.capacity = threading.BoundedSemaphore(limit)
    server.default, server.routes, server.token = default, routes, token
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=8765)
    parser.add_argument("max_inflight", type=int, nargs="?", default=24)
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args()
    if args.max_inflight < 1:
        parser.error("max_inflight must be positive")
    routes = {}
    for name, route in (("CHAT", "/v1/chat/completions"), ("EMBEDDING", "/v1/embeddings")):
        if os.getenv("UPSTREAM_" + name + "_BASE_URL"):
            routes[route] = upstream("UPSTREAM_" + name)
    with gateway((os.getenv("PROXY_BIND", "0.0.0.0"), args.port), upstream("UPSTREAM"),
                 routes, paper=args.paper, limit=args.max_inflight) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
