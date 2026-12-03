"""Offline contract and HTTP transport tests for LongMemOSClient (pure stdlib)."""

from __future__ import annotations

from datetime import datetime, timezone
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from client_factory import registry  # noqa: E402
from client_factory.longmemos_client import (  # noqa: E402
    LongMemOSClient,
    LongMemOSError,
    _to_rfc3339,
)
from utils.ingest_helpers import inject_time, session_id_kwargs  # noqa: E402
from utils.search_helpers import DEFAULT_SEARCH_DISPATCH, dispatch_search  # noqa: E402
from utils.streaming import delete_user_data, is_timeout_error  # noqa: E402

try:
    import pandas as _pd  # noqa: F401
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False


def _start_mock_server():
    state = {
        "connections": 0,
        "requests": [],
        "idempotency": {},
        "scopes": {},
        "events": {},
        "epochs": {},
        "seq": 0,
        "scripted": [],
        "drop_after_first_on_conn": False,
        "lock": threading.Lock(),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            with state["lock"]:
                state["connections"] += 1

        def log_message(self, format, *args):
            return

        def _send(
            self,
            status: int,
            body: dict | bytes,
            headers: dict[str, str] | None = None,
            close_conn: bool = False,
        ):
            raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if close_conn:
                self.send_header("Connection", "close")
                self.close_connection = True
            if headers:
                for k, v in headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if raw:
                self.wfile.write(raw)
            self.wfile.flush()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            req_headers = {k.lower(): v for k, v in self.headers.items()}

            with state["lock"]:
                state["requests"].append((self.path, body, req_headers))
                if state["scripted"]:
                    action = state["scripted"].pop(0)
                else:
                    action = None

            if action is not None:
                kind = action[0]
                if kind == "drop":
                    self.connection.close()
                    self.close_connection = True
                    return
                if kind == "timeout":
                    import time
                    time.sleep(action[1])
                    return
                if kind == "status":
                    st, payload = action[1], action[2]
                    extra_h = action[3] if len(action) > 3 else None
                    self._send(st, payload, headers=extra_h)
                    return

            if req_headers.get("authorization") != "Bearer test-secret-key":
                self._send(401, {"error_code": "AUTH_INVALID_TOKEN", "detail": "unauthorized"})
                return

            with state["lock"]:
                if self.path == "/v2/memories/ingest":
                    idem = req_headers.get("idempotency-key")
                    if idem and idem in state["idempotency"]:
                        self._send(200, state["idempotency"][idem])
                        return
                    state["seq"] += 1
                    eid = f"evt_{state['seq']:06d}"
                    scope = body["write_scope"]
                    ep = state["epochs"].get(scope, 0)
                    raw_bytes = body["raw_payload"].encode("utf-8")
                    import hashlib
                    payload_sha = hashlib.sha256(raw_bytes).hexdigest()
                    eff = body.get("effective_at") or "2026-01-01T00:00:00Z"
                    state["events"][eid] = {"raw_bytes": raw_bytes, "scope": scope}
                    state["scopes"].setdefault((scope, ep), []).append(
                        {
                            "event_id": eid,
                            "source_scope": scope,
                            "classification": body.get("classification", "internal"),
                            "version_state": "active",
                            "superseded_by": None,
                            "effective_at": eff,
                            "excerpt": body["raw_payload"],
                            "sha256_digest": payload_sha,
                            "utf8_byte_span": [0, len(raw_bytes)],
                        }
                    )
                    resp = {
                        "event_id": eid,
                        "logical_seq": state["seq"],
                        "write_scope": scope,
                        "payload_sha256": payload_sha,
                        "utf8_byte_len": len(raw_bytes),
                        "committed_at": "2026-01-01T00:00:01Z",
                        "idempotency_replayed": False,
                    }
                    if idem:
                        state["idempotency"][idem] = {**resp, "idempotency_replayed": True}
                    self._send(201, resp)
                    return

                if self.path == "/v2/memories/recall":
                    query_l = body["query"].lower()
                    top_k = body["top_k"]
                    hits = []
                    for scope in body["read_scopes"]:
                        ep = state["epochs"].get(scope, 0)
                        for rec in state["scopes"].get((scope, ep), []):
                            if any(tok in rec["excerpt"].lower() for tok in query_l.split()):
                                hits.append(rec)
                    self._send(200, {"items": hits[:top_k], "server_logical_seq": state["seq"], "recall_latency_ms": 0.5})
                    return

                if self.path == "/v2/memories/verify":
                    import hashlib
                    ev = state["events"].get(body["event_id"])
                    if ev is None:
                        self._send(404, {"detail": "event_id not found"})
                        return
                    span = body.get("utf8_byte_span")
                    raw_b = ev["raw_bytes"]
                    span_b = raw_b[span[0]:span[1]] if span else raw_b
                    recomp = hashlib.sha256(span_b).hexdigest()
                    self._send(
                        200,
                        {
                            "verified": recomp == body["expected_sha256"].lower(),
                            "recomputed_sha256": recomp,
                            "raw_span_text": span_b.decode("utf-8"),
                            "scope_uri": ev["scope"],
                        },
                    )
                    return

                if self.path == "/v2/memories/scopes/reset":
                    scope = body["scope"]
                    new_ep = state["epochs"].get(scope, 0) + 1
                    state["epochs"][scope] = new_ep
                    state["scopes"].pop((scope, new_ep - 1), None)
                    self._send(200, {"scope": scope, "reset": True, "epoch_gen": new_ep, "purged_events": 1})
                    return

            self._send(404, {"detail": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state


class TestLongMemOSClientConfig(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.copy()
        for k in list(os.environ):
            if k.startswith("LONGMEMOS_"):
                os.environ.pop(k)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._old)

    def test_requires_base_url_and_api_key(self):
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_BASE_URL"):
            LongMemOSClient()
        os.environ["LONGMEMOS_BASE_URL"] = "http://127.0.0.1:8080"
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_API_KEY"):
            LongMemOSClient()

    def test_validates_url_top_k_timeout_and_scope_prefix(self):
        os.environ["LONGMEMOS_API_KEY"] = "k1"
        os.environ["LONGMEMOS_BASE_URL"] = "ftp://bad.host"
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_BASE_URL"):
            LongMemOSClient()

        os.environ["LONGMEMOS_BASE_URL"] = "https://eval.example.com/"
        os.environ["LONGMEMOS_TOP_K"] = "0"
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_TOP_K"):
            LongMemOSClient()

        os.environ["LONGMEMOS_TOP_K"] = "20"
        os.environ["LONGMEMOS_TIMEOUT_SEC"] = "0"
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_TIMEOUT_SEC"):
            LongMemOSClient()

        os.environ["LONGMEMOS_TIMEOUT_SEC"] = "15"
        os.environ["LONGMEMOS_SCOPE_PREFIX"] = "org:BadUppercase"
        with self.assertRaisesRegex(ValueError, "LONGMEMOS_SCOPE_PREFIX"):
            LongMemOSClient()

        os.environ["LONGMEMOS_SCOPE_PREFIX"] = "org:omnimemeval/proj:p1"
        client = LongMemOSClient()
        self.assertEqual(client.base_url, "https://eval.example.com")
        self.assertNotIn("k1", repr(client))
        client.close()

    def test_registry_registration_and_create_client(self):
        os.environ["LONGMEMOS_BASE_URL"] = "http://127.0.0.1:8080"
        os.environ["LONGMEMOS_API_KEY"] = "test-secret-key"
        self.assertIn("longmemos", registry.SUPPORTED_LIBS)
        client = registry.create_client("longmemos")
        self.assertIsInstance(client, LongMemOSClient)
        client.close()

    def test_user_scope_collision_resistance(self):
        client = LongMemOSClient(base_url="http://127.0.0.1:8080", api_key="k")
        s_a = client.user_scope("User_A")
        s_b = client.user_scope("user_a")
        s_c = client.user_scope("a/b")
        s_d = client.user_scope("a-b")
        s_ws0 = client.user_scope("u1")
        s_ws1 = client.user_scope(" u1")
        s_ws2 = client.user_scope("u1 ")
        # Feeding derived segment back as raw user_id must not alias original user_id
        derived_seg = s_a.split("/user:", 1)[1]
        s_reentry = client.user_scope(derived_seg)

        scopes = [s_a, s_b, s_c, s_d, s_ws0, s_ws1, s_ws2, s_reentry]
        self.assertEqual(len(scopes), len(set(scopes)))
        self.assertTrue(all(s.startswith("org:omnimemeval/user:u1_") for s in scopes))
        self.assertLessEqual(len(client.user_scope("X" * 400)), 256)
        client.close()

    def test_env_template_has_placeholders_only(self):
        tpl = Path(__file__).resolve().parents[3] / "env_examples" / ".env.longmemos"
        text = tpl.read_text(encoding="utf-8")
        self.assertIn('LONGMEMOS_BASE_URL="<LONGMEMOS_BASE_URL>"', text)
        self.assertIn('LONGMEMOS_API_KEY="<YOUR_LONGMEMOS_API_KEY>"', text)
        self.assertIn('ANSWER_API_KEY="<YOUR_ANSWER_API_KEY>"', text)
        self.assertIn('EVAL_API_KEY="<YOUR_EVAL_API_KEY>"', text)


class TestLongMemOSHttpBehavior(unittest.TestCase):
    def setUp(self):
        self.srv, self.state = _start_mock_server()
        port = self.srv.server_address[1]
        self.client = LongMemOSClient(
            base_url=f"http://127.0.0.1:{port}",
            api_key="test-secret-key",
            top_k=20,
            timeout_sec=2.0,
            max_retries=3,
        )

    def tearDown(self):
        self.client.close()
        self.srv.shutdown()
        self.srv.server_close()

    def test_add_search_verify_delete_and_keepalive_reuse(self):
        self.client.add(
            [
                {
                    "role": "user",
                    "name": "Caroline",
                    "content": "I love chamomile tea.",
                    "chat_time": "1:56 pm on 8 May, 2023",
                },
                {
                    "role": "user",
                    "name": "Melanie",
                    "content": "Melanie: Chamomile tea is calming.",
                    "chat_time": "2023-05-08T14:00:00Z",
                },
            ],
            "user_a",
            session_key="session_1",
        )
        self.client.add(
            [{"role": "user", "content": "UserB chamomile secret."}],
            "user_b",
            session_key="session_1",
        )

        # Keep-Alive: 3 add calls + search + verify + delete reuse 1 socket connection
        hits_a = self.client.search("chamomile", "user_a", 50)
        self.assertEqual(len(hits_a), 2)
        self.assertTrue(all("2023-05-08" in h for h in hits_a))
        self.assertFalse(any("UserB" in h for h in hits_a))

        # No double speaker prefix + session_id in allowlisted metadata
        ing_bodies = [b for p, b, _ in self.state["requests"] if p == "/v2/memories/ingest"]
        self.assertEqual(ing_bodies[0]["raw_payload"], "Caroline: I love chamomile tea.")
        self.assertEqual(ing_bodies[0]["effective_at"], "2023-05-08T13:56:00Z")
        self.assertEqual(ing_bodies[0]["metadata"]["session_id"], "session_1")
        self.assertEqual(ing_bodies[1]["raw_payload"], "Melanie: Chamomile tea is calming.")

        raw = self.client.recall_raw("chamomile", "user_a", top_k=2)
        ver = self.client.verify(
            raw["items"][0]["event_id"],
            raw["items"][0]["sha256_digest"],
            raw["items"][0]["utf8_byte_span"],
        )
        self.assertTrue(ver["verified"])

        # User-scoped delete via streaming.delete_user_data leaves user_b intact
        ok, err = delete_user_data("longmemos", self.client, "user_a")
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(self.client.search("chamomile", "user_a", 20), [])
        hits_b = self.client.search("chamomile", "user_b", 20)
        self.assertEqual(len(hits_b), 1)
        self.assertIn("UserB chamomile secret.", hits_b[0])
        self.assertEqual(self.state["connections"], 1)

    def test_keepalive_reconnect_on_drop_and_retry_idempotency(self):
        self.client.add([{"role": "user", "content": "Warmup turn."}], "u1")
        with self.state["lock"]:
            self.state["scripted"] = [
                ("drop",),
                ("status", 429, {"error_code": "RATE_LIMIT_EXCEEDED", "detail": "slow down"}, {"Retry-After": "0"}),
                ("status", 503, {"detail": "unavailable"}),
            ]
        with patch("time.sleep") as mock_sleep:
            res = self.client.add([{"role": "user", "content": "Retried turn."}], "u1")
        self.assertEqual(len(res), 1)
        self.assertGreaterEqual(self.state["connections"], 2)
        self.assertGreaterEqual(mock_sleep.call_count, 3)

        # Idempotency-Key must be identical across retries of the same message
        ing_headers = [h for p, _, h in self.state["requests"] if p == "/v2/memories/ingest" and _["raw_payload"] == "Retried turn."]
        keys = {h["idempotency-key"] for h in ing_headers}
        self.assertEqual(len(keys), 1)

    def test_4xx_fail_fast_without_secret_leak(self):
        for status in (400, 401, 403, 413):
            with self.subTest(status=status):
                self.state["requests"].clear()
                with self.state["lock"]:
                    self.state["scripted"] = [("status", status, {"error_code": "ERR", "detail": "bad"})]
                with patch("time.sleep") as mock_sleep:
                    with self.assertRaises(LongMemOSError) as ctx:
                        self.client.search("q", "u1", 5)
                self.assertEqual(ctx.exception.status, status)
                self.assertNotIn("test-secret-key", str(ctx.exception))
                self.assertEqual(len(self.state["requests"]), 1)
                mock_sleep.assert_not_called()

    def test_timeout_preserves_timeout_error_chain(self):
        fast = LongMemOSClient(
            base_url=self.client.base_url,
            api_key="test-secret-key",
            timeout_sec=0.05,
            max_retries=1,
        )
        try:
            with self.state["lock"]:
                self.state["scripted"] = [("timeout", 0.3), ("timeout", 0.3)]
            with patch("time.sleep"):
                with self.assertRaises(LongMemOSError) as ctx:
                    fast.search("q", "u1", 5)
            self.assertTrue(is_timeout_error(ctx.exception))
        finally:
            fast.close()

    def test_time_parser_and_shared_dispatch_hooks(self):
        self.assertEqual(_to_rfc3339("1:56 pm on 8 May, 2023"), "2023-05-08T13:56:00Z")
        self.assertEqual(_to_rfc3339("2023-05-08"), "2023-05-08T00:00:00Z")
        self.assertEqual(_to_rfc3339(1_700_000_000_000), _to_rfc3339(1_700_000_000))

        msgs = [{"role": "user", "content": "hi"}]
        extra = inject_time(msgs, datetime(2024, 1, 2, 3, 4, tzinfo=timezone.utc), "longmemos")
        self.assertEqual(extra, {})
        self.assertEqual(msgs[0]["chat_time"], "2024-01-02T03:04:00+00:00")
        self.assertEqual(session_id_kwargs("longmemos", "s1"), {"session_key": "s1"})
        self.assertIn("longmemos", DEFAULT_SEARCH_DISPATCH)

        mock_client = Mock()
        mock_client.search.return_value = ["[2024-01-02T03:04:00Z] fact"]
        ctx, _, _, raw = dispatch_search("longmemos", mock_client, "q", "u1", 30)
        mock_client.search.assert_called_once_with("q", "u1", 30)
        self.assertIn("fact", ctx)
        self.assertIn("fact", raw)

    @unittest.skipUnless(_HAS_PANDAS, "pandas required for LoCoMo scripts")
    def test_locomo_shared_store_ingest_and_search_hooks(self):
        from locomo.locomo_ingestion import ingest_session
        from locomo.locomo_search import search_query

        meta = {
            "session_date": "1:56 pm on 8 May, 2023",
            "conv_idx": 0,
            "session_key": "session_1",
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "speaker_a_user_id": "locomo_exp_user_0_speaker_a_v1",
            "speaker_b_user_id": "locomo_exp_user_0_speaker_b_v1",
        }
        session = [
            {"speaker": "Caroline", "text": "Look at this!", "blip_caption": "sunset over the lake"},
            {"speaker": "Melanie", "text": "Hey Caroline."},
        ]
        # Full roundtrip through real LongMemOSClient into mock server preserves caption, session & turn_index
        ingest_session(self.client, session, "longmemos", dict(meta))
        ing_bodies = [b for p, b, _ in self.state["requests"] if p == "/v2/memories/ingest"]
        self.assertEqual(len(ing_bodies), 2)
        self.assertEqual(ing_bodies[0]["raw_payload"], "Caroline: Look at this! [image: sunset over the lake]")
        self.assertEqual(ing_bodies[0]["metadata"]["session_id"], "session_1")
        self.assertEqual(ing_bodies[0]["metadata"]["turn_index"], 0)
        self.assertEqual(ing_bodies[1]["metadata"]["turn_index"], 1)

        ctx, _, _, raw = search_query(self.client, "sunset lake", dict(meta), "longmemos", top_k=20)
        self.assertIn("sunset over the lake", ctx)
        self.assertIn("sunset over the lake", raw)

    def test_whitespace_and_cross_path_alias_isolation_across_delete(self):
        self.client.add([{"role": "user", "content": "SecretOne for plain u1."}], "u1")
        self.client.add([{"role": "user", "content": "SecretOne for padded u1."}], " u1 ")
        derived_seg = self.client.user_scope("User_A").split("/user:", 1)[1]
        self.client.add([{"role": "user", "content": "SecretOne for User_A."}], "User_A")
        self.client.add([{"role": "user", "content": "SecretOne for derived seg."}], derived_seg)

        ok, err = delete_user_data("longmemos", self.client, "u1")
        self.assertTrue(ok and err is None)
        self.assertEqual(self.client.search("SecretOne", "u1", 20), [])
        self.assertEqual(len(self.client.search("SecretOne", " u1 ", 20)), 1)

        delete_user_data("longmemos", self.client, "User_A")
        self.assertEqual(self.client.search("SecretOne", "User_A", 20), [])
        self.assertEqual(len(self.client.search("SecretOne", derived_seg, 20)), 1)

    def test_empty_or_invalid_2xx_protocol_responses_fail_closed(self):
        bad_bodies = [
            b"",
            b"   ",
            b"not-json",
            b"[]",
        ]
        for raw_body in bad_bodies:
            with self.subTest(body=raw_body):
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, raw_body)]
                with self.assertRaises(LongMemOSError):
                    delete_user_data("longmemos", self.client, "u1")

                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, raw_body)]
                with self.assertRaises(LongMemOSError):
                    self.client.search("q", "u1", 5)

        # Incomplete reset ack fields on HTTP 200 must also raise
        for ack in (
            {},
            {"reset": False, "scope": self.client.user_scope("u1"), "epoch_gen": 1},
            {"reset": True, "scope": "org:omnimemeval/user:wrong", "epoch_gen": 1},
            {"reset": True, "scope": self.client.user_scope("u1"), "epoch_gen": 0},
        ):
            with self.subTest(ack=ack):
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, ack)]
                with self.assertRaises(LongMemOSError):
                    delete_user_data("longmemos", self.client, "u1")

        # Malformed or mismatched ingest 2xx acknowledgements must fail closed
        ing_payload = "ContractTestPayload"
        import hashlib
        ing_sha = hashlib.sha256(ing_payload.encode("utf-8")).hexdigest()
        u1_scope = self.client.user_scope("u1")
        bad_ingests = [
            {"event_id": "evt_1", "write_scope": u1_scope},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": "0" * 64, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00Z", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": 999, "logical_seq": 1, "committed_at": "2026-01-01T00:00:00Z", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 0, "committed_at": "2026-01-01T00:00:00Z", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha + "\n", "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00Z", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "not-a-timestamp", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00+01:60", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00+01:99", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00-00:99", "idempotency_replayed": False},
            {"event_id": "evt_1", "write_scope": u1_scope, "payload_sha256": ing_sha, "utf8_byte_len": len(ing_payload), "logical_seq": 1, "committed_at": "2026-01-01T00:00:00+24:00", "idempotency_replayed": False},
        ]
        for ack in bad_ingests:
            with self.subTest(bad_ingest=ack):
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 201, ack)]
                with self.assertRaises(LongMemOSError):
                    self.client.add([{"role": "user", "content": ing_payload}], "u1")

        # Valid Z and +01:59 offsets accepted on ingest committed_at and recall/search effective_at
        valid_item = {
            "event_id": "evt_1",
            "source_scope": u1_scope,
            "classification": "internal",
            "version_state": "active",
            "superseded_by": None,
            "effective_at": "2026-01-01T00:00:00Z",
            "excerpt": "valid text",
            "sha256_digest": hashlib.sha256(b"valid text").hexdigest(),
            "utf8_byte_span": [0, 10],
        }
        for good_ts in ("2026-01-01T00:00:00Z", "2026-01-01T00:00:00+01:59"):
            with self.subTest(good_ts=good_ts):
                good_ing = {
                    "event_id": "evt_ok",
                    "logical_seq": 1,
                    "write_scope": u1_scope,
                    "payload_sha256": ing_sha,
                    "utf8_byte_len": len(ing_payload),
                    "committed_at": good_ts,
                    "idempotency_replayed": False,
                }
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 201, good_ing)]
                self.assertEqual(self.client.add([{"role": "user", "content": ing_payload}], "u1")[0]["committed_at"], good_ts)
                good_rec = {**valid_item, "effective_at": good_ts}
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, {"items": [good_rec], "server_logical_seq": 1})]
                self.assertEqual(self.client.recall_raw("q", "u1", 5)["items"][0]["effective_at"], good_ts)
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, {"items": [good_rec], "server_logical_seq": 1})]
                self.assertEqual(self.client.search("q", "u1", 5), [f"[{good_ts}] valid text"])

        # Malformed recall items in non-empty list must raise rather than silently returning []
        cn_excerpt = "测试"  # 6 UTF-8 bytes
        bad_recall_lists = [
            ["not-a-dict"],
            [{}],
            [{**valid_item, "excerpt": ""}],
            [{**valid_item, "source_scope": "org:omnimemeval/user:wrong"}],
            [{**valid_item, "sha256_digest": "0" * 64}],
            [{**valid_item, "sha256_digest": hashlib.sha256(b"valid text").hexdigest() + "\n"}],
            [{**valid_item, "utf8_byte_span": [5, 5]}],
            [{**valid_item, "excerpt": cn_excerpt, "sha256_digest": hashlib.sha256(cn_excerpt.encode("utf-8")).hexdigest(), "utf8_byte_span": [0, 1]}],
            [valid_item, {**valid_item, "excerpt": cn_excerpt, "sha256_digest": hashlib.sha256(cn_excerpt.encode("utf-8")).hexdigest(), "utf8_byte_span": [0, 1]}],
            [{**valid_item, "classification": "unknown"}],
            [{**valid_item, "classification": ["internal"]}],
            [{**valid_item, "version_state": {"state": "active"}}],
            [{**valid_item, "effective_at": "not-a-timestamp"}],
            [{**valid_item, "effective_at": "2026-02-30T00:00:00Z"}],
            [{**valid_item, "effective_at": "2026-01-01T00:00:00Z\n"}],
            [{**valid_item, "effective_at": "2026-01-01T00:00:00+01:60"}],
            [{**valid_item, "effective_at": "2026-01-01T00:00:00+01:99"}],
            [{**valid_item, "effective_at": "2026-01-01T00:00:00-00:99"}],
            [{**valid_item, "effective_at": "2026-01-01T00:00:00+24:00"}],
        ]
        for items in bad_recall_lists:
            with self.subTest(bad_items=items):
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, {"items": items, "server_logical_seq": 1})]
                with self.assertRaises(LongMemOSError):
                    self.client.recall_raw("q", "u1", 5)
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, {"items": items, "server_logical_seq": 1})]
                with self.assertRaises(LongMemOSError):
                    self.client.search("q", "u1", 5)

        # Malformed or mismatched verify 2xx acknowledgements & trailing-newline expected_sha256 must fail closed
        raw_ok = "ok"
        ok_sha = hashlib.sha256(raw_ok.encode("utf-8")).hexdigest()
        with self.assertRaises(ValueError):
            self.client.verify("evt_1", ok_sha + "\n", [0, 2])
        exp_sha = "b" * 64
        bad_verifies = [
            {"verified": True, "recomputed_sha256": "", "raw_span_text": raw_ok, "scope_uri": u1_scope},
            {"verified": True, "recomputed_sha256": "not-hex", "raw_span_text": raw_ok, "scope_uri": u1_scope},
            {"verified": True, "recomputed_sha256": ok_sha + "\n", "raw_span_text": raw_ok, "scope_uri": u1_scope},
            {"verified": True, "recomputed_sha256": "c" * 64, "raw_span_text": raw_ok, "scope_uri": u1_scope},
            {"verified": True, "recomputed_sha256": ok_sha, "raw_span_text": "tampered", "scope_uri": u1_scope},
            {"verified": "yes", "recomputed_sha256": exp_sha, "raw_span_text": raw_ok, "scope_uri": u1_scope},
            {"verified": False, "recomputed_sha256": exp_sha, "scope_uri": u1_scope},
            {"verified": False, "recomputed_sha256": ok_sha, "raw_span_text": raw_ok, "scope_uri": ""},
        ]
        for ack in bad_verifies:
            with self.subTest(bad_verify=ack):
                target_sha = ok_sha if ack.get("recomputed_sha256", "").startswith(ok_sha[:8]) else exp_sha
                with self.state["lock"]:
                    self.state["scripted"] = [("status", 200, ack)]
                with self.assertRaises(LongMemOSError):
                    self.client.verify("evt_1", target_sha, [0, 2])

        # Valid empty search response {"items": []} still cleanly returns []
        self.assertEqual(self.client.search("NonexistentQueryToken", "u1", 5), [])

    def test_multi_session_turn_index_and_caption_preserved(self):
        self.client.add(
            [
                {"role": "user", "name": "Alice", "content": "Photo share", "blip_caption": "mountain cabin", "turn_index": 0},
                {"role": "assistant", "name": "Bot", "content": "Nice view.", "turn_index": 1},
            ],
            "multi_u",
            session_key="session_1",
        )
        self.client.add(
            [
                {"role": "user", "name": "Alice", "content": "Next session msg", "turn_index": 0},
            ],
            "multi_u",
            session_key="session_2",
        )
        # Omitted or None session_id omits metadata.session_id; explicit blank / control chars / >4096B raise LongMemOSError
        self.client.add([{"role": "user", "content": "No session id"}], "multi_u")
        self.client.add([{"role": "user", "content": "Null session id"}], "multi_u", session_key=None)

        req_before = len(self.state["requests"])
        for bad_sid in ("", "   ", "bad\nsess", "s1\n", "\ns1", "s1\r", "s1\t", "s1\x00", "s1\x7f", "x" * 4097):
            with self.subTest(bad_sid=repr(bad_sid)):
                with self.assertRaises(LongMemOSError):
                    self.client.add([{"role": "user", "content": "Rejected"}], "multi_u", session_key=bad_sid)
                with self.assertRaises(LongMemOSError):
                    self.client.add([{"role": "user", "content": "Rejected", "session_id": bad_sid}], "multi_u")
        self.assertEqual(len(self.state["requests"]), req_before)

        # G2-07: Mixed batch where a trailing item has an invalid session_id sends ZERO HTTP requests
        with self.assertRaises(LongMemOSError) as mix_ctx:
            self.client.add(
                [
                    {"role": "user", "content": "BatchFirstValidToken", "session_id": "good_s"},
                    {"role": "user", "content": "BatchSecondBadToken", "session_id": "bad_s\n"},
                ],
                "multi_u",
            )
        self.assertEqual(mix_ctx.exception.error_code, "INVALID_SESSION_ID")
        self.assertEqual(len(self.state["requests"]), req_before)
        self.assertEqual(self.client.search("BatchFirstValidToken", "multi_u", 10), [])

        # Exact 128B & 129B (43-hanzi) session IDs pass through raw without client-side hashing
        exact_128 = "s" * 128
        han_a = "\u7532" * 43
        han_b = "\u4e59" * 43
        self.assertEqual(len(han_a.encode("utf-8")), 129)
        self.client.add([{"role": "user", "content": "Exact 128B session"}], "multi_u", session_key=exact_128)
        self.client.add([{"role": "user", "content": "Alpha hanzi session"}], "multi_u", session_key=han_a)
        self.client.add([{"role": "user", "content": "Beta hanzi session"}], "multi_u", session_key=han_b)

        ing = [b for p, b, _ in self.state["requests"] if p == "/v2/memories/ingest"]
        self.assertEqual(ing[0]["raw_payload"], "Alice: Photo share [image: mountain cabin]")
        self.assertEqual((ing[0]["metadata"]["session_id"], ing[0]["metadata"]["turn_index"]), ("session_1", 0))
        self.assertEqual((ing[1]["metadata"]["session_id"], ing[1]["metadata"]["turn_index"]), ("session_1", 1))
        self.assertEqual((ing[2]["metadata"]["session_id"], ing[2]["metadata"]["turn_index"]), ("session_2", 0))
        self.assertNotIn("session_id", ing[3]["metadata"])
        self.assertNotIn("session_id", ing[4]["metadata"])
        self.assertEqual(ing[5]["metadata"]["session_id"], exact_128)
        self.assertEqual(ing[6]["metadata"]["session_id"], han_a)
        self.assertEqual(ing[7]["metadata"]["session_id"], han_b)


if __name__ == "__main__":
    unittest.main()
