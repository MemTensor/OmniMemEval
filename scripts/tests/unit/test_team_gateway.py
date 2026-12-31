"""Offline tests for the TeamStateBench task gateway (loopback only)."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import pytest

from collaborative_memory.team_gateway import MODEL, Audit, ObservedReply, gateway


def completed(model=MODEL, **usage):
    payload = {"type": "response.completed", "response": {"model": model, "usage": usage}}
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def test_only_qwen_with_temporary_token(monkeypatch):
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers["Authorization"],
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(completed(input_tokens=12, output_tokens=3))

    monkeypatch.setenv("GATEWAY_TOKEN", "before")
    with HTTPServer(("127.0.0.1", 0), Provider) as provider:
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{provider.server_port}/v1"
            with gateway(origin, "fixture-key", "127.0.0.1", disable_thinking=True) as (url, audit):
                audit.expect_memory("a note")
                token = os.environ["GATEWAY_TOKEN"]

                def post(path="/responses", auth=token, model=MODEL):
                    text = "<team_memory>\na note\n</team_memory>\nprompt"
                    payload = dict(model=model, stream=True, input=[dict(role="user", content=[dict(text=text)])])
                    req = Request(url + path, json.dumps(payload).encode(),
                                  {"Authorization": "Bearer " + auth, "Content-Type": "application/json"})
                    with build_opener(ProxyHandler({})).open(req, timeout=3) as response:
                        return response.read()

                with pytest.raises(HTTPError, match="401"):
                    post(auth="wrong")
                with pytest.raises(HTTPError, match="400"):
                    post(model="wrong")
                with pytest.raises(HTTPError, match="400"):
                    post(path="/chat/completions")
                assert post() == completed(input_tokens=12, output_tokens=3)
                assert audit.totals() == dict(calls=1, model=MODEL, input_tokens=12, output_tokens=3)
                assert len(requests) == 1
                path, auth, body = requests[0]
                assert (path, auth) == ("/v1/responses", "Bearer fixture-key")
                assert body["enable_thinking"] is False
            assert os.environ["GATEWAY_TOKEN"] == "before"
        finally:
            provider.shutdown()
            thread.join()


def test_missing_or_wrong_receipt_is_not_a_success():
    audit = Audit(None)
    with pytest.raises(ValueError, match="team memory"):
        audit.totals()
    audit.injected = True
    for payload in (b"", completed(model="wrong", input_tokens=1, output_tokens=1),
                    completed(input_tokens=42), completed(input_tokens=42, output_tokens=0)):
        buf = BytesIO(payload)
        buf.headers = {}
        audit.rows = [{}]
        with ObservedReply(buf, audit.rows[0]) as reply:
            while reply.read(7):
                pass
        with pytest.raises(ValueError):
            audit.totals()


def test_fragmented_completion():
    payload = completed(input_tokens=6, output_tokens=2)
    buf = BytesIO(payload)
    buf.headers = {}
    row = {}
    with ObservedReply(buf, row) as reply:
        while reply.read(3):
            pass
    assert row == dict(model=MODEL, input_tokens=6, output_tokens=2)
