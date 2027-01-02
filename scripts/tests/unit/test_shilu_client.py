"""Offline unit tests for the Shilu User Memory adapter."""

from __future__ import annotations

import gc
import hashlib
import json
import stat
import subprocess
import threading
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

from client_factory import SUPPORTED_LIBS, create_client
from client_factory.shilu_client import (
    SUPPORTED_SHILU_VERSION,
    _SIDECAR_DIRNAME,
    _TAG_FILENAME,
    ShiluClient,
    _erasure_receipt_path,
    _parse_epoch_us,
    _user_dir_name,
)
from locomo.locomo_search import search_query as locomo_search_query
from utils.ingest_helpers import _CHAT_TIME_LIBS, _SESSION_KEY_LIBS, inject_time, session_id_kwargs
from utils.search_helpers import DEFAULT_SEARCH_DISPATCH, dispatch_search
from utils.streaming import delete_user_data


def _make_fake_binary(tmp_path: Path) -> Path:
    """Create a tiny executable stub for offline tests without the Rust binary."""
    script = tmp_path / "fake-shilu"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _extract_import_records(raw_jsonl: str) -> list[dict]:
    records: list[dict] = []
    for line in (raw_jsonl or "").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "records" in row:
            for item in row["records"]:
                merged = dict(item)
                merged.setdefault("source", row["source"])
                merged.setdefault("idempotency_key", row.get("idempotency_key"))
                records.append(merged)
        else:
            records.append(row)
    return records


def test_registration_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    assert SUPPORTED_SHILU_VERSION == "0.5.2"
    assert "shilu" in SUPPORTED_LIBS
    assert "shilu" in DEFAULT_SEARCH_DISPATCH
    assert "shilu" in _CHAT_TIME_LIBS
    assert "shilu" in _SESSION_KEY_LIBS

    client = create_client("shilu")
    assert isinstance(client, ShiluClient)
    assert client.binary == str(fake_bin.resolve())
    assert client.read_mode == "adapter"
    assert client.coverage_first is True
    assert client.read_whole_if_fits is True
    assert client.deep_read is True
    assert client.wide_budget is False
    assert client.max_bytes is None
    assert client.nav_sidecar is False

    msgs = [{"role": "user", "content": "hi"}]
    extra = inject_time(msgs, datetime(2026, 1, 10, 9, 0, tzinfo=timezone.utc), "shilu")
    assert extra == {}
    assert msgs[0]["chat_time"] == "2026-01-10T09:00:00+00:00"
    assert session_id_kwargs("shilu", "sess_1") == {"session_key": "sess_1"}


def test_config_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHILU_BINARY", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(FileNotFoundError):
        ShiluClient()

    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_NAMESPACE", "file,clip")
    with pytest.raises(ValueError, match="single non-empty namespace"):
        ShiluClient()

    monkeypatch.setenv("SHILU_NAMESPACE", "file")
    monkeypatch.setenv("SHILU_READ_MODE", "invalid")
    with pytest.raises(ValueError, match="SHILU_READ_MODE"):
        ShiluClient()

    monkeypatch.setenv("SHILU_READ_MODE", "adapter")
    monkeypatch.setenv("SHILU_NAV_SIDECAR", "1")
    with pytest.raises(ValueError, match="SHILU_NAV_EMBED_URL"):
        ShiluClient()

    monkeypatch.setenv("SHILU_NAV_EMBED_URL", "http://127.0.0.1:19351/v1")
    monkeypatch.setenv("SHILU_NAV_EMBED_MODEL", "embeddinggemma-2-Q8_0")
    monkeypatch.setenv("SHILU_COVERAGE_FIRST", "0")
    with pytest.raises(ValueError, match="SHILU_COVERAGE_FIRST=1"):
        ShiluClient()

    monkeypatch.setenv("SHILU_COVERAGE_FIRST", "1")
    monkeypatch.setenv("SHILU_NAV_SIDECAR", "maybe")
    with pytest.raises(ValueError, match="boolean"):
        ShiluClient()


@pytest.mark.parametrize(
    ("wide_budget", "max_bytes"),
    [(None, 65537), ("0", 65537), ("1", 262145), ("0", 0), ("1", 0)],
)
def test_max_bytes_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wide_budget: str | None, max_bytes: int
) -> None:
    monkeypatch.setenv("SHILU_BINARY", str(_make_fake_binary(tmp_path)))
    if wide_budget is None:
        monkeypatch.delenv("SHILU_WIDE_BUDGET", raising=False)
    else:
        monkeypatch.setenv("SHILU_WIDE_BUDGET", wide_budget)
    monkeypatch.setenv("SHILU_MAX_BYTES", str(max_bytes))
    with pytest.raises(ValueError, match="SHILU_MAX_BYTES"):
        ShiluClient()


@pytest.mark.parametrize(
    ("name", "value", "required"),
    [("SHILU_READ_MODE", "cli", "adapter"), ("SHILU_COVERAGE_FIRST", "0", "1")],
)
def test_wide_budget_requires_coverage_first_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str, required: str
) -> None:
    monkeypatch.setenv("SHILU_BINARY", str(_make_fake_binary(tmp_path)))
    monkeypatch.setenv("SHILU_WIDE_BUDGET", "1")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^SHILU_WIDE_BUDGET requires {name}={required}$"):
        ShiluClient()


def test_user_dir_name_isolation() -> None:
    d1 = _user_dir_name("User_A")
    d2 = _user_dir_name("user-a")
    assert d1 != d2
    assert d1.startswith("user-a-")
    assert d2.startswith("user-a-")
    with pytest.raises(ValueError):
        _user_dir_name("   ")


def test_parse_epoch_us() -> None:
    assert _parse_epoch_us("2026-01-10T09:00:00Z") == 1768035600_000_000
    assert _parse_epoch_us("2023/05/20 (Sat) 02:21") == int(
        datetime(2023, 5, 20, 2, 21, tzinfo=timezone.utc).timestamp() * 1_000_000
    )
    assert _parse_epoch_us("2023/05/20 (Sat) 02:21 UTC") == int(
        datetime(2023, 5, 20, 2, 21, tzinfo=timezone.utc).timestamp() * 1_000_000
    )
    assert _parse_epoch_us("Sep 04, 2025, 18:42:18") == int(
        datetime(2025, 9, 4, 18, 42, 18, tzinfo=timezone.utc).timestamp() * 1_000_000
    )
    assert _parse_epoch_us(1768035600) == 1768035600_000_000
    assert _parse_epoch_us(None) == 0
    assert _parse_epoch_us("not-a-date") == 0


def test_packed_session_s7_metadata_and_undated_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    captured: list[dict] = []

    def fake_run(cmd, *, input=None, **_kw):
        db_path = Path(cmd[cmd.index("--db") + 1])
        trust_path = Path(cmd[cmd.index("--trust") + 1])
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "init":
            db_path.write_text("", encoding="utf-8")
            trust_path.mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if subcmd == "import":
            payload = json.loads((input or "").strip())
            captured.append(payload)
            tag = hashlib.sha256(payload["records"][0]["logical"].encode("utf-8")).hexdigest()
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"inserted": 1, "skipped_idempotent": 0, "logical_tags": [tag]}), stderr=""
            )
        raise AssertionError(subcmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    client = ShiluClient()

    client.add(
        [
            {"role": "user", "content": "Hello", "chat_time": "2026-01-10T09:00:00Z"},
            {"role": "assistant", "content": "Hi there!", "chat_time": "2026-01-10T09:00:00Z"},
        ],
        "alice",
        session_key="sess-1",
    )
    assert len(captured) == 1
    pack = captured[0]
    assert pack["source"] == "sess-1"
    assert "auto_parent" not in pack
    recs = pack["records"]
    assert len(recs) == 2
    assert recs[0]["text"] == "Hello"
    assert recs[1]["text"] == "Hi there!"
    assert recs[0]["occurred_from"] == 1768035600_000_000
    assert recs[1]["occurred_from"] == 1768035600_000_000
    assert recs[0]["private_meta"]["speaker"] == "user"
    assert recs[0]["private_meta"]["actor"] == "user"
    assert "prev_turn" not in recs[0]["private_meta"]
    assert recs[1]["private_meta"]["speaker"] == "assistant"
    assert recs[1]["private_meta"]["prev_turn"] == recs[0]["private_meta"]["turn_id"]
    assert recs[0]["private_meta"]["session_thread"] == recs[1]["private_meta"]["session_thread"]

    # Reusing the same session_key with different messages uses disjoint turn_ids.
    client.add(
        [{"role": "user", "content": "Second batch", "chat_time": "2026-01-10T09:00:00Z"}],
        "alice",
        session_key="sess-1",
    )
    assert captured[1]["records"][0]["private_meta"]["turn_id"] != recs[0]["private_meta"]["turn_id"]

    # Undated turns (e.g. PersonaMem v2) omit occurred_from and mark date_precision=unknown.
    client.add([{"role": "user", "content": "I prefer quiet cafes."}], "alice")
    undated_pack = captured[2]
    assert undated_pack["source"].startswith("batch-")
    assert undated_pack["records"][0]["observed_us"] == 0
    assert "occurred_from" not in undated_pack["records"][0]
    assert undated_pack["records"][0]["private_meta"]["date_precision"] == "unknown"


def _install_fake_shilu_adapter(monkeypatch: pytest.MonkeyPatch):
    """Install a controllable in-memory fake ``shilu_adapter`` module."""
    state: dict[str, object] = {
        "clients": [],
        "adapter_inits": [],
        "read_calls": [],
        "format_calls": [],
    }

    class FakeCapability:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeLocalProtocolClient:
        def __init__(self, binary, db, trust, *, allow, mode="serve", timeout=120):
            self.binary = binary
            self.db = db
            self.trust = trust
            self.allow = list(allow)
            self.mode = mode
            self.timeout = timeout
            self.closed = False
            self.capabilities = {"domain_id": f"dom-{Path(db).parent.name}"}
            state["clients"].append(self)

        def close(self):
            self.closed = True

    class FakeAdapter:
        def __init__(self, client, capability, *, domain_id, nav_port=None):
            self.client = client
            self.capability = capability
            self.domain_id = domain_id
            self.nav_port = nav_port
            state["adapter_inits"].append(
                {"client": client, "domain_id": domain_id, "nav_port": nav_port}
            )

        def read(self, question, **kw):
            state["read_calls"].append({"question": question, **kw})
            return {
                "evidence": [
                    {
                        "w": 1,
                        "revision": 1,
                        "namespace": "file",
                        "source": "sess-1",
                        "speaker": "user",
                        "actor": "user",
                        "text": f"verified:{question}",
                    }
                ],
                "coverage_summary": {"exhausted": True, "shown_turns": 1, "shown_sources": 1},
            }

    def fake_format(evidence, *, include_weekday=False, coverage=None):
        state["format_calls"].append(
            {"evidence": evidence, "include_weekday": include_weekday, "coverage": coverage}
        )
        return f"=== PACKET ===\n[w1@r1 user] {evidence[0]['text']}"

    mod = types.SimpleNamespace(
        Adapter=FakeAdapter,
        LocalProtocolClient=FakeLocalProtocolClient,
        ReaderCapability=FakeCapability,
        format_evidence_packet=fake_format,
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: mod)
    return state


def test_adapter_mode_read_lifecycle_and_question_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    state = _install_fake_shilu_adapter(monkeypatch)

    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("db", encoding="utf-8")
    (user_dir / "trust").mkdir()
    (user_dir / _TAG_FILENAME).write_text("a" * 64, encoding="utf-8")

    # dispatch_search forwards LongMemEval question_date and clamps top_k > 32.
    context, duration_ms, reflect_answer, raw_context = dispatch_search(
        "shilu",
        client,
        "What did I drink last week?",
        "alice",
        50,
        question_date="2023/05/20 (Sat) 02:21",
    )
    assert reflect_answer is None
    assert duration_ms >= 0.0
    assert "=== PACKET ===" in context and "verified:What did I drink last week?" in raw_context
    assert len(state["clients"]) == 1
    assert state["clients"][0].mode == "serve"
    call = state["read_calls"][0]
    assert call["limit"] == 32
    assert call["coverage_first"] is True
    assert call["read_whole_if_fits"] is True
    assert call["deep_read"] is True
    assert call["pack_max_bytes"] is None
    assert "wide_budget" not in call
    assert call["now_us"] == _parse_epoch_us("2023/05/20 (Sat) 02:21")
    assert state["format_calls"][0]["include_weekday"] is True

    # Second search reuses the cached persistent stdio client.
    client.search("follow up", "alice", top_k=10)
    assert len(state["clients"]) == 1
    assert state["clients"][0].closed is False

    # LoCoMo search returns a single non-duplicated conversation context.
    l_ctx, _l_ms, l_ref, l_raw = locomo_search_query(
        client,
        "coffee",
        {
            "conv_id": "conv-0",
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "speaker_a_user_id": "alice",
            "speaker_b_user_id": "bob",
        },
        "shilu",
        top_k=20,
    )
    assert l_ref is None
    assert l_ctx.count("=== PACKET ===") == 1
    assert "Memories for user Caroline" not in l_ctx
    assert l_raw.count("=== PACKET ===") == 1

    # delete() closes the cached reader BEFORE running forget.
    def fake_forget(cmd, *, input=None, **_kw):
        assert state["clients"][0].closed is True
        plan = "c" * 64
        if "--expected" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_forget)
    client.delete("alice")
    assert not user_dir.exists()


def test_adapter_mode_fails_loudly_when_package_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    def missing_adapter():
        raise ImportError("SHILU_READ_MODE=adapter requires the `shilu-adapter` package")

    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", missing_adapter)
    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("db", encoding="utf-8")
    (user_dir / "trust").mkdir()

    with pytest.raises(ImportError, match="shilu-adapter"):
        client.search("hello", "alice", top_k=5)


def test_optional_nav_sidecar_mounting_and_user_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_NAV_SIDECAR", "1")
    monkeypatch.setenv("SHILU_NAV_EMBED_URL", "http://127.0.0.1:19351/v1")
    monkeypatch.setenv("SHILU_NAV_EMBED_MODEL", "embeddinggemma-2-Q8_0")
    state = _install_fake_shilu_adapter(monkeypatch)

    sidecar_inits: list[dict] = []

    class FakeEmbedder:
        row_independent = True

        def __init__(self, base_url, model_id, **kw):
            self.base_url = base_url
            self.model_id = model_id
            self.kw = kw

        def embed_docs(self, texts):
            return texts

        def embed_query(self, query):
            return query

    class FakeSidecar:
        def __init__(self, client, namespaces, cache_dir, **kw):
            sidecar_inits.append(
                {"client": client, "namespaces": namespaces, "cache_dir": Path(cache_dir), **kw}
            )

        def suggest(self, question, *, time_window=None):
            return [1]

    fake_nav = types.SimpleNamespace(
        LlamaServerEmbedder=FakeEmbedder,
        SemanticNavSidecar=FakeSidecar,
    )
    monkeypatch.setattr("client_factory.shilu_client._load_semantic_nav", lambda _p=None: fake_nav)

    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("db", encoding="utf-8")
    (user_dir / "trust").mkdir()

    hits = client.search("preference query", "alice", top_k=20)
    assert len(hits) == 1
    assert len(sidecar_inits) == 1
    assert sidecar_inits[0]["cache_dir"] == user_dir / _SIDECAR_DIRNAME
    assert sidecar_inits[0]["allow_row_prune"] is True
    assert callable(state["adapter_inits"][0]["nav_port"])
    client.close()
    assert state["clients"][0].closed is True


def test_gc_finalizer_and_cross_instance_eviction_closes_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    state = _install_fake_shilu_adapter(monkeypatch)

    for idx in range(6):
        c = ShiluClient()
        uid = f"user_{idx}"
        udir = c._user_store_dir(uid)
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "canonical.db").write_text("db", encoding="utf-8")
        (udir / "trust").mkdir(exist_ok=True)
        c.search("hello", uid, top_k=5)
        del c
    gc.collect()
    assert len(state["clients"]) == 6
    assert all(proto.closed for proto in state["clients"])

    # Cross-instance eviction: deleter client closes reader held by a separate live client.
    reader_client = ShiluClient()
    deleter_client = ShiluClient()
    udir = reader_client._user_store_dir("shared_u")
    udir.mkdir(parents=True, exist_ok=True)
    (udir / "canonical.db").write_text("db", encoding="utf-8")
    (udir / "trust").mkdir(exist_ok=True)
    (udir / _TAG_FILENAME).write_text("a" * 64, encoding="utf-8")
    reader_client.search("hello", "shared_u", top_k=5)
    live_proto = state["clients"][-1]
    assert live_proto.closed is False

    def fake_forget(cmd, *, input=None, **_kw):
        assert live_proto.closed is True
        plan = "d" * 64
        if "--expected" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_forget)
    deleter_client.delete("shared_u")
    assert live_proto.closed is True
    reader_client.close()
    deleter_client.close()


def test_concurrent_lru_never_evicts_active_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    barrier = threading.Barrier(5, timeout=10)
    clients: list[object] = []
    closed_while_reading: list[bool] = []

    class FakeCapability:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeProto:
        def __init__(self, binary, db, trust, *, allow, mode="serve", timeout=120):
            self.closed = False
            self.capabilities = {"domain_id": Path(db).parent.name}
            clients.append(self)

        def close(self):
            self.closed = True

    class FakeAdapter:
        def __init__(self, proto, cap, *, domain_id, nav_port=None):
            self.proto = proto

        def read(self, question, **kw):
            barrier.wait()
            closed_while_reading.append(self.proto.closed)
            return {"evidence": [{"w": 1, "revision": 1, "namespace": "file", "source": "s", "text": "ok"}]}

    mod = types.SimpleNamespace(
        Adapter=FakeAdapter,
        LocalProtocolClient=FakeProto,
        ReaderCapability=FakeCapability,
        format_evidence_packet=lambda ev, **_kw: ev[0]["text"],
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: mod)

    client = ShiluClient()
    for i in range(5):
        udir = client._user_store_dir(f"u{i}")
        udir.mkdir(parents=True)
        (udir / "canonical.db").write_text("db", encoding="utf-8")
        (udir / "trust").mkdir()

    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            assert client.search("q", f"u{i}", top_k=5) == ["ok"]
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert not errors
    assert closed_while_reading == [False] * 5
    # After all 5 finish, idle eviction trims cache down to _MAX_CACHED_CLIENTS (4).
    assert sum(1 for c in clients if c.closed) == 1
    client.close()
    assert all(c.closed for c in clients)


def test_close_during_concurrent_init_leaves_zero_leaked_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    init_entered = threading.Barrier(6, timeout=10)
    proceed_init = threading.Event()
    created: list[object] = []

    class FakeCapability:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeProto:
        def __init__(self, binary, db, trust, *, allow, mode="serve", timeout=120):
            self.closed = False
            self.capabilities = {"domain_id": Path(db).parent.name}
            created.append(self)
            init_entered.wait()
            assert proceed_init.wait(timeout=10)

        def close(self):
            self.closed = True

    class FakeAdapter:
        def __init__(self, proto, cap, *, domain_id, nav_port=None):
            self.proto = proto

        def read(self, question, **kw):
            assert self.proto.closed is False
            return {"evidence": [{"w": 1, "revision": 1, "namespace": "file", "source": "s", "text": "ok"}]}

    mod = types.SimpleNamespace(
        Adapter=FakeAdapter,
        LocalProtocolClient=FakeProto,
        ReaderCapability=FakeCapability,
        format_evidence_packet=lambda ev, **_kw: ev[0]["text"],
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: mod)

    client = ShiluClient()
    for i in range(5):
        udir = client._user_store_dir(f"init_u{i}")
        udir.mkdir(parents=True)
        (udir / "canonical.db").write_text("db", encoding="utf-8")
        (udir / "trust").mkdir()

    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            assert client.search("q", f"init_u{i}", top_k=5) == ["ok"]
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    init_entered.wait()
    client.close()
    proceed_init.set()
    for t in threads:
        t.join(timeout=15)

    assert not errors
    assert len(created) == 5
    # Every client initialized across close() must be deterministically closed on release.
    assert all(p.closed for p in created)
    assert client._cached_readers == {}


def test_cross_instance_delete_waits_for_inflight_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    in_read = threading.Event()
    allow_finish = threading.Event()

    class FakeCapability:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeProto:
        def __init__(self, binary, db, trust, *, allow, mode="serve", timeout=120):
            self.db = Path(db)
            self.closed = False
            self.capabilities = {"domain_id": self.db.parent.name}

        def close(self):
            self.closed = True

    class FakeAdapter:
        def __init__(self, proto, cap, *, domain_id, nav_port=None):
            self.proto = proto

        def read(self, question, **kw):
            in_read.set()
            assert allow_finish.wait(timeout=10)
            assert self.proto.db.is_file()
            return {"evidence": [{"w": 1, "revision": 1, "namespace": "file", "source": "s", "text": "ok"}]}

    mod = types.SimpleNamespace(
        Adapter=FakeAdapter,
        LocalProtocolClient=FakeProto,
        ReaderCapability=FakeCapability,
        format_evidence_packet=lambda ev, **_kw: ev[0]["text"],
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: mod)

    reader = ShiluClient()
    deleter = ShiluClient()
    udir = reader._user_store_dir("race_u")
    udir.mkdir(parents=True)
    (udir / "canonical.db").write_text("db", encoding="utf-8")
    (udir / "trust").mkdir()
    (udir / _TAG_FILENAME).write_text("a" * 64, encoding="utf-8")

    def fake_forget(cmd, *, input=None, **_kw):
        plan = "a" * 64
        if "--expected" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_forget)

    errors: list[Exception] = []
    del_done = threading.Event()

    def do_search() -> None:
        try:
            assert reader.search("q", "race_u", top_k=5) == ["ok"]
        except Exception as exc:
            errors.append(exc)

    def do_delete() -> None:
        try:
            deleter.delete("race_u")
        except Exception as exc:
            errors.append(exc)
        finally:
            del_done.set()

    t_search = threading.Thread(target=do_search)
    t_search.start()
    assert in_read.wait(timeout=10)
    t_del = threading.Thread(target=do_delete)
    t_del.start()
    assert not del_done.wait(timeout=0.05)
    allow_finish.set()
    t_search.join(timeout=10)
    t_del.join(timeout=10)
    assert not errors
    assert not udir.exists()
    reader.close()
    deleter.close()


@pytest.mark.parametrize(
    ("wide_budget", "max_bytes"),
    [("0", 1), ("0", 65536), ("1", 131072), ("1", 262144), ("1", None)],
)
def test_adapter_read_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wide_budget: str, max_bytes: int | None
) -> None:
    monkeypatch.setenv("SHILU_BINARY", str(_make_fake_binary(tmp_path)))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_WIDE_BUDGET", wide_budget)
    monkeypatch.setenv("SHILU_MAX_BYTES", "" if max_bytes is None else str(max_bytes))
    state = _install_fake_shilu_adapter(monkeypatch)

    with ShiluClient() as client:
        user_dir = client._user_store_dir("alice")
        user_dir.mkdir(parents=True)
        (user_dir / "canonical.db").touch()
        (user_dir / "trust").mkdir()
        client.search("coffee", "alice")

    (call,) = state["read_calls"]
    assert call["pack_max_bytes"] == max_bytes
    if wide_budget == "1":
        assert call["wide_budget"] is True
    else:
        assert "wide_budget" not in call


def test_explicit_max_bytes_enforces_hard_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_MAX_BYTES", "100")

    weekday_flags: list[bool] = []

    class FakeCapability:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeProto:
        def __init__(self, *args, **kw):
            self.capabilities = {"domain_id": "d"}

        def close(self):
            pass

    class FakeAdapter:
        def __init__(self, *args, **kw):
            pass

        def read(self, question, **kw):
            assert kw["pack_max_bytes"] == 100
            return {
                "evidence": [
                    {"w": i, "namespace": "file", "source": f"s{i}", "text": "x" * 40}
                    for i in range(1, 5)
                ],
                "coverage_summary": {"exhausted": True, "shown_turns": 4, "shown_sources": 4, "omitted_by_budget": 0},
            }

    def fake_fmt(items, *, include_weekday=False, coverage=None):
        weekday_flags.append(include_weekday)
        return "\n".join(it["text"] for it in items)

    mod = types.SimpleNamespace(
        Adapter=FakeAdapter,
        LocalProtocolClient=FakeProto,
        ReaderCapability=FakeCapability,
        format_evidence_packet=fake_fmt,
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: mod)

    client = ShiluClient()
    udir = client._user_store_dir("alice")
    udir.mkdir(parents=True)
    (udir / "canonical.db").write_text("db", encoding="utf-8")
    (udir / "trust").mkdir()

    hits = client.search("q", "alice", top_k=10)
    assert len(hits) == 1
    assert len(hits[0].encode("utf-8")) <= 100
    assert weekday_flags and all(flag is True for flag in weekday_flags)
    client.close()


def test_delete_retry_succeeds_after_confirmed_forget_and_rmtree_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")

    client = ShiluClient()
    udir = client._user_store_dir("alice")
    udir.mkdir(parents=True)
    (udir / "canonical.db").write_text("db", encoding="utf-8")
    (udir / "trust").mkdir()
    (udir / _TAG_FILENAME).write_text("a" * 64, encoding="utf-8")
    sidecar = udir / _SIDECAR_DIRNAME
    sidecar.mkdir()
    (sidecar / "base_e0.npz").write_bytes(b"sidecar")

    erased = {"done": False, "forget_calls": 0, "verify_calls": 0}

    def fake_run(cmd, *, input=None, **_kw):
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "forget":
            erased["forget_calls"] += 1
            if erased["done"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: no live target")
            plan = "e" * 64
            if "--expected" not in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\n", stderr="")
            erased["done"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked\n", stderr="")
        if subcmd == "verify":
            erased["verify_calls"] += 1
            live = 0 if erased["done"] else 1
            return subprocess.CompletedProcess(cmd, 0, stdout=f"PASS seq=2 live={live} erased=1\n", stderr="")
        raise AssertionError(subcmd)

    monkeypatch.setattr(subprocess, "run", fake_run)

    # First attempt: forget succeeds, sidecar purged, external receipt persisted,
    # simulate partial deletion (tag removed) + EACCES before canonical.db removed.
    real_unlink = Path.unlink
    fail_db_once = {"armed": True}

    def flaky_unlink(self_path, *args, **kw):
        if self_path == udir / "canonical.db" and fail_db_once["armed"]:
            fail_db_once["armed"] = False
            (udir / _TAG_FILENAME).unlink()
            raise PermissionError("simulated EACCES on canonical.db")
        return real_unlink(self_path, *args, **kw)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)

    with pytest.raises(PermissionError, match="simulated EACCES"):
        client.delete("alice")
    receipt_path = _erasure_receipt_path(udir)
    assert not sidecar.exists()
    assert not (udir / _TAG_FILENAME).exists()
    assert receipt_path.is_file()
    assert erased["forget_calls"] == 2

    # Second attempt: transient verify timeout MUST preserve the external receipt
    # and refuse deletion so a third attempt can still recover cleanly.
    verify_timeout = {"armed": True}

    def flaky_verify_run(cmd, *, input=None, **_kw):
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "verify" and verify_timeout["armed"]:
            verify_timeout["armed"] = False
            raise subprocess.TimeoutExpired(cmd, timeout=1)
        return fake_run(cmd, input=input, **_kw)

    monkeypatch.setattr(subprocess, "run", flaky_verify_run)
    with pytest.raises(subprocess.TimeoutExpired):
        client.delete("alice")
    assert udir.is_dir() and (udir / "canonical.db").is_file()
    assert receipt_path.is_file()

    # Third attempt: verify recovers (live=0) -> skips forget and finishes cleanup.
    client.delete("alice")
    assert not udir.exists()
    assert not receipt_path.exists()
    assert erased["forget_calls"] == 2
    assert erased["verify_calls"] == 1

    # ENOSPC while writing external receipt fails BEFORE irreversible forget --expected.
    udir_enospc = client._user_store_dir("enospc_u")
    udir_enospc.mkdir(parents=True)
    (udir_enospc / "canonical.db").write_text("db", encoding="utf-8")
    (udir_enospc / "trust").mkdir()
    (udir_enospc / _TAG_FILENAME).write_text("c" * 64, encoding="utf-8")
    erased["done"] = False
    monkeypatch.setattr(
        "client_factory.shilu_client._atomic_write_text",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(28, "No space left on device")),
    )
    with pytest.raises(OSError, match="No space left on device"):
        client.delete("enospc_u")
    assert erased["done"] is False  # irreversible forget --expected NEVER ran!
    assert (udir_enospc / "canonical.db").is_file()

    # Forged external receipt when store still has live=1 MUST fail closed and still run forget.
    monkeypatch.undo()
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")
    monkeypatch.setattr(subprocess, "run", fake_run)
    udir2 = client._user_store_dir("bob")
    udir2.mkdir(parents=True)
    (udir2 / "canonical.db").write_text("db", encoding="utf-8")
    (udir2 / "trust").mkdir()
    (udir2 / _TAG_FILENAME).write_text("b" * 64, encoding="utf-8")
    _erasure_receipt_path(udir2).write_text(
        json.dumps({"logical_tag": "b" * 64, "plan": "f" * 64}), encoding="utf-8"
    )
    erased["done"] = False
    before_calls = erased["forget_calls"]
    client.delete("bob")
    assert not udir2.exists()
    assert erased["forget_calls"] == before_calls + 2  # did NOT skip forget when live=1


def test_add_search_delete_and_user_isolation_cli_mode_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")

    client = ShiluClient()
    stores: dict[str, dict[str, object]] = {}
    forget_calls: list[tuple[str, list[str]]] = []

    def fake_run(cmd, *, input=None, **_kw):
        db_path = Path(cmd[cmd.index("--db") + 1])
        trust_path = Path(cmd[cmd.index("--trust") + 1])
        user_key = str(db_path.parent)
        subcmd = cmd[cmd.index("--allow") + 2]

        if subcmd == "init":
            db_path.write_text("", encoding="utf-8")
            trust_path.mkdir(parents=True, exist_ok=True)
            stores[user_key] = {"items": [], "erased": False}
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if subcmd == "import":
            state = stores[user_key]
            items = state["items"]
            assert isinstance(items, list)
            tags = []
            for rec in _extract_import_records(input or ""):
                raw = rec["text"].encode("utf-8")
                sha = hashlib.sha256(raw).hexdigest()
                tag = hashlib.sha256(rec["logical"].encode("utf-8")).hexdigest()
                tags.append(tag)
                if not any(i["idem"] == rec["idempotency_key"] and i["text"] == rec["text"] for i in items):
                    items.append({"w": len(items) + 1, "text": rec["text"], "sha": sha, "idem": rec["idempotency_key"]})
            payload = {"inserted": len(tags), "skipped_idempotent": 0, "logical_tags": tags}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "locate":
            state = stores[user_key]
            req = json.loads(input or "{}")
            terms = [t.lower() for t in req["query"].split() if t]
            hits = []
            for item in state["items"]:
                if any(t in item["text"].lower() for t in terms):
                    hits.append({"w": item["w"], "quote_sha256": item["sha"]})
            payload = {"cursor": "root-hash-1", "evidence": hits[: req["limit"]]}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "open":
            state = stores[user_key]
            req = json.loads(input or "{}")
            item = next(i for i in state["items"] if i["w"] == req["witness"])
            raw = item["text"].encode("utf-8")
            start = req["offset"]
            chunk = raw[start : start + req["length"]]
            payload = {
                "cursor": req["cursor"],
                "evidence": [
                    {
                        "w": item["w"],
                        "derived": False,
                        "offset": start,
                        "length": len(chunk),
                        "total_bytes": len(raw),
                        "range_sha256": hashlib.sha256(chunk).hexdigest(),
                        "quote_sha256": item["sha"],
                        "text": chunk.decode("utf-8"),
                    }
                ],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "forget":
            forget_calls.append((user_key, cmd))
            plan = "a" * 64
            if "--expected" not in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"targets=1 plan={plan}\n", stderr="")
            stores[user_key]["erased"] = True
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked seq=2 epoch=1 journal={'b'*64}\n", stderr=""
            )

        raise AssertionError(f"Unexpected subcommand: {subcmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Two distinct users write under the same session key.
    client.add(
        [{"role": "user", "content": "My favorite drink is yirgacheffe.", "chat_time": "2026-01-10T09:00:00Z"}],
        "alice",
        session_key="sess-1",
    )
    client.add(
        [{"role": "user", "content": "My favorite drink is sencha.", "chat_time": "2026-01-10T09:00:00Z"}],
        "bob",
        session_key="sess-1",
    )

    alice_hits = client.search("yirgacheffe sencha", "alice", top_k=5)
    bob_hits = client.search("yirgacheffe sencha", "bob", top_k=5)
    assert len(alice_hits) == 1 and "yirgacheffe" in alice_hits[0]
    assert len(bob_hits) == 1 and "sencha" in bob_hits[0]

    # Verify dispatch_search integration.
    context, duration_ms, reflect_answer, raw_context = dispatch_search(
        "shilu", client, "yirgacheffe", "alice", 5
    )
    assert "yirgacheffe" in context
    assert "yirgacheffe" in raw_context
    assert reflect_answer is None
    assert duration_ms >= 0.0

    # Delete alice via streaming helper; verify cryptographic forget ran and bob stays intact.
    ok, err = delete_user_data("shilu", client, "alice")
    assert ok is True and err is None
    assert len(forget_calls) == 2  # preview + expected confirm
    assert not client._user_store_dir("alice").exists()
    assert client.search("yirgacheffe", "alice", top_k=5) == []
    assert len(client.search("sencha", "bob", top_k=5)) == 1


def test_open_rejects_corrupted_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")
    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("", encoding="utf-8")
    (user_dir / "trust").mkdir()

    def fake_run(cmd, *, input=None, **_kw):
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "locate":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"cursor": "c1", "evidence": [{"w": 1, "quote_sha256": "0" * 64}]}), stderr=""
            )
        if subcmd == "open":
            part = b"tampered"
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "cursor": "c1",
                        "evidence": [
                            {
                                "w": 1,
                                "derived": False,
                                "offset": 0,
                                "length": len(part),
                                "total_bytes": len(part),
                                "range_sha256": hashlib.sha256(part).hexdigest(),
                                "quote_sha256": "0" * 64,
                                "text": "tampered",
                            }
                        ],
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad cmd")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Quote SHA-256 verification failed"):
        client.search("tampered", "alice", top_k=5)


def _setup_two_users_for_delete_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    preview_stdout: str | None = None,
    confirm_returncode: int = 0,
    confirm_stderr: str = "",
) -> tuple[ShiluClient, list[tuple[str, list[str]]]]:
    """Populate two isolated user stores and install a controllable fake shilu CLI."""
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")

    client = ShiluClient()
    stores: dict[str, dict[str, object]] = {}
    forget_calls: list[tuple[str, list[str]]] = []

    def fake_run(cmd, *, input=None, **_kw):
        db_path = Path(cmd[cmd.index("--db") + 1])
        trust_path = Path(cmd[cmd.index("--trust") + 1])
        user_key = str(db_path.parent)
        subcmd = cmd[cmd.index("--allow") + 2]

        if subcmd == "init":
            db_path.write_text("populated", encoding="utf-8")
            trust_path.mkdir(parents=True, exist_ok=True)
            stores[user_key] = {"items": []}
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if subcmd == "import":
            items = stores[user_key]["items"]
            assert isinstance(items, list)
            tags = []
            for rec in _extract_import_records(input or ""):
                raw = rec["text"].encode("utf-8")
                sha = hashlib.sha256(raw).hexdigest()
                tag = hashlib.sha256(rec["logical"].encode("utf-8")).hexdigest()
                tags.append(tag)
                items.append({"w": len(items) + 1, "text": rec["text"], "sha": sha})
            payload = {"inserted": len(tags), "skipped_idempotent": 0, "logical_tags": tags}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "locate":
            state = stores[user_key]
            req = json.loads(input or "{}")
            terms = [t.lower() for t in req["query"].split() if t]
            hits = [
                {"w": item["w"], "quote_sha256": item["sha"]}
                for item in state["items"]
                if any(t in item["text"].lower() for t in terms)
            ]
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"cursor": "root-hash-1", "evidence": hits[: req["limit"]]}), stderr=""
            )

        if subcmd == "open":
            state = stores[user_key]
            req = json.loads(input or "{}")
            item = next(i for i in state["items"] if i["w"] == req["witness"])
            raw = item["text"].encode("utf-8")
            chunk = raw[req["offset"] : req["offset"] + req["length"]]
            payload = {
                "cursor": req["cursor"],
                "evidence": [
                    {
                        "w": item["w"],
                        "derived": False,
                        "offset": req["offset"],
                        "length": len(chunk),
                        "total_bytes": len(raw),
                        "range_sha256": hashlib.sha256(chunk).hexdigest(),
                        "quote_sha256": item["sha"],
                        "text": chunk.decode("utf-8"),
                    }
                ],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "verify":
            live = len(stores[user_key]["items"])
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"PASS seq=1 live={live} erased=0\n", stderr=""
            )

        if subcmd == "forget":
            forget_calls.append((user_key, cmd))
            plan = "a" * 64
            if "--expected" not in cmd:
                stdout = f"targets=1 plan={plan}\n" if preview_stdout is None else preview_stdout
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
            if confirm_returncode != 0:
                return subprocess.CompletedProcess(cmd, confirm_returncode, stdout="", stderr=confirm_stderr)
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"targets=1 plan={plan}\nrevoked seq=2 epoch=1 journal={'b'*64}\n", stderr=""
            )

        raise AssertionError(f"Unexpected subcommand: {subcmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    client.add(
        [{"role": "user", "content": "Alice drinks yirgacheffe.", "chat_time": "2026-01-10T09:00:00Z"}],
        "alice",
        session_key="sess-1",
    )
    client.add(
        [{"role": "user", "content": "Bob drinks sencha.", "chat_time": "2026-01-10T09:00:00Z"}],
        "bob",
        session_key="sess-1",
    )
    return client, forget_calls


def test_delete_keeps_store_when_tag_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, forget_calls = _setup_two_users_for_delete_failure(tmp_path, monkeypatch)
    alice_dir = client._user_store_dir("alice")
    (alice_dir / _TAG_FILENAME).unlink()

    with pytest.raises(RuntimeError, match="missing"):
        client.delete("alice")

    ok, err = delete_user_data("shilu", client, "alice", skip_errors=True)
    assert ok is False and err and "missing" in err
    assert forget_calls == []
    assert alice_dir.is_dir() and (alice_dir / "canonical.db").is_file()
    assert len(client.search("yirgacheffe", "alice", top_k=5)) == 1
    assert len(client.search("sencha", "bob", top_k=5)) == 1


def test_delete_keeps_store_when_tag_file_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, forget_calls = _setup_two_users_for_delete_failure(tmp_path, monkeypatch)
    alice_dir = client._user_store_dir("alice")
    (alice_dir / _TAG_FILENAME).write_text("   \n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="empty"):
        client.delete("alice")

    ok, err = delete_user_data("shilu", client, "alice", skip_errors=True)
    assert ok is False and err and "empty" in err
    assert forget_calls == []
    assert alice_dir.is_dir() and (alice_dir / "canonical.db").is_file()
    assert len(client.search("yirgacheffe", "alice", top_k=5)) == 1
    assert len(client.search("sencha", "bob", top_k=5)) == 1


def test_delete_keeps_store_when_preview_plan_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, forget_calls = _setup_two_users_for_delete_failure(
        tmp_path, monkeypatch, preview_stdout="targets=1 (no plan token)\n"
    )
    alice_dir = client._user_store_dir("alice")

    with pytest.raises(RuntimeError, match="parse forget plan"):
        client.delete("alice")

    ok, err = delete_user_data("shilu", client, "alice", skip_errors=True)
    assert ok is False and err and "parse forget plan" in err
    assert len(forget_calls) == 2  # preview only on both attempts; never confirm
    assert all("--expected" not in cmd for _, cmd in forget_calls)
    assert alice_dir.is_dir() and (alice_dir / "canonical.db").is_file()
    assert len(client.search("yirgacheffe", "alice", top_k=5)) == 1
    assert len(client.search("sencha", "bob", top_k=5)) == 1


def test_delete_keeps_store_when_forget_confirmation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, forget_calls = _setup_two_users_for_delete_failure(
        tmp_path,
        monkeypatch,
        confirm_returncode=1,
        confirm_stderr="simulated confirmation failure",
    )
    alice_dir = client._user_store_dir("alice")

    with pytest.raises(RuntimeError, match="shilu forget failed"):
        client.delete("alice")

    ok, err = delete_user_data("shilu", client, "alice", skip_errors=True)
    assert ok is False and err and "simulated confirmation failure" in err
    assert any("--expected" in cmd for _, cmd in forget_calls)
    assert alice_dir.is_dir() and (alice_dir / "canonical.db").is_file()
    assert len(client.search("yirgacheffe", "alice", top_k=5)) == 1
    assert len(client.search("sencha", "bob", top_k=5)) == 1


def test_open_rejects_empty_chunk_for_nonzero_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "cli")
    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("", encoding="utf-8")
    (user_dir / "trust").mkdir()

    def fake_run(cmd, *, input=None, **_kw):
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "locate":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"cursor": "c1", "evidence": [{"w": 1, "quote_sha256": "0" * 64}]}), stderr=""
            )
        if subcmd == "open":
            empty_sha = hashlib.sha256(b"").hexdigest()
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "cursor": "c1",
                        "evidence": [
                            {
                                "w": 1,
                                "derived": False,
                                "offset": 0,
                                "length": 0,
                                "total_bytes": 12,
                                "range_sha256": empty_sha,
                                "quote_sha256": "0" * 64,
                                "text": "",
                            }
                        ],
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad cmd")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Empty chunk returned"):
        client.search("anything", "alice", top_k=5)


def test_adapter_delegates_original_query_without_client_rewrite_or_forced_exhaustive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "adapter")
    monkeypatch.delenv("SHILU_MAX_BYTES", raising=False)

    calls: list[tuple[str, dict[str, object]]] = []

    class FakeProtoClient:
        capabilities = {"domain_id": "d1"}

        def __init__(self, *_a, **_kw):
            pass

        def close(self):
            pass

    class FakeAdapter:
        def __init__(self, *_a, **_kw):
            pass

        def read(self, question, **kw):
            calls.append((question, dict(kw)))
            return {
                "evidence": [],
                "coverage_summary": {"total_authorized_sources": 50, "exhausted": False},
            }

    fake_mod = types.SimpleNamespace(
        LocalProtocolClient=FakeProtoClient,
        Adapter=FakeAdapter,
        ReaderCapability=lambda **kw: kw,
        format_evidence_packet=lambda ev, **_kw: "\n".join(x["text"] for x in ev),
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: fake_mod)

    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("", encoding="utf-8")
    (user_dir / "trust").mkdir()

    try:
        # Original query passes once without client-side rewriting or forced exhaustive kwarg.
        assert client.search("How many shirts for my 5-day trip to Costa Rica?", "alice", top_k=20) == []
        assert len(calls) == 1
        assert calls[0][0] == "How many shirts for my 5-day trip to Costa Rica?"
        assert "exhaustive" not in calls[0][1]
        assert calls[0][1]["pack_max_bytes"] is None
        assert calls[0][1]["deep_read"] is True
    finally:
        client.close()


def test_bounded_packet_trim_recomputes_min_max_ts_and_strips_v1_embed_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setenv("SHILU_READ_MODE", "adapter")
    monkeypatch.setenv("SHILU_MAX_BYTES", "64")
    monkeypatch.setenv("SHILU_NAV_SIDECAR", "1")
    monkeypatch.setenv("SHILU_NAV_EMBED_URL", "http://127.0.0.1:19458/v1/")
    monkeypatch.setenv("SHILU_NAV_EMBED_MODEL", "embeddinggemma-2-Q8_0")

    seen_embed_urls: list[str] = []
    seen_covs: list[dict[str, object]] = []

    class FakeProtoClient:
        capabilities = {"domain_id": "d1"}

        def __init__(self, *_a, **_kw):
            pass

        def close(self):
            pass

    class FakeEmbedder:
        row_independent = True

        def __init__(self, base_url, *_a, **_kw):
            seen_embed_urls.append(base_url)

        def embed_docs(self, texts):
            return []

        def embed_query(self, q):
            return []

    class FakeSidecar:
        def __init__(self, *_a, **_kw):
            pass

        def suggest(self, *_a, **_kw):
            return []

    class FakeAdapter:
        def __init__(self, *_a, **_kw):
            pass

        def read(self, question, **kw):
            return {
                "evidence": [
                    {"w": 1, "namespace": "file", "source": "s1", "occurred_from": 1000, "text": "keep-short"},
                    {"w": 2, "namespace": "file", "source": "s2", "occurred_from": 9000, "text": "x" * 100},
                ],
                "coverage_summary": {
                    "exhausted": True,
                    "shown_turns": 2,
                    "shown_sources": 2,
                    "omitted_by_budget": 0,
                    "min_ts": 1000,
                    "max_ts": 9000,
                },
            }

    def fake_format(ev, *, include_weekday=False, coverage=None):
        seen_covs.append(dict(coverage or {}))
        return "|".join(x["text"] for x in ev)

    fake_mod = types.SimpleNamespace(
        LocalProtocolClient=FakeProtoClient,
        Adapter=FakeAdapter,
        ReaderCapability=lambda **kw: kw,
        format_evidence_packet=fake_format,
    )
    fake_nav = types.SimpleNamespace(
        LlamaServerEmbedder=FakeEmbedder,
        SemanticNavSidecar=FakeSidecar,
    )
    monkeypatch.setattr("client_factory.shilu_client._load_shilu_adapter", lambda: fake_mod)
    monkeypatch.setattr("client_factory.shilu_client._load_semantic_nav", lambda _p=None: fake_nav)

    client = ShiluClient()
    user_dir = client._user_store_dir("alice")
    user_dir.mkdir(parents=True)
    (user_dir / "canonical.db").write_text("", encoding="utf-8")
    (user_dir / "trust").mkdir()
    try:
        out = client.search("hello", "alice", top_k=20)
        assert out == ["keep-short"]
        assert seen_embed_urls == ["http://127.0.0.1:19458"]
        assert seen_covs[-1]["exhausted"] is False
        assert seen_covs[-1]["shown_turns"] == 1
        assert seen_covs[-1]["min_ts"] == 1000
        assert seen_covs[-1]["max_ts"] == 1000
    finally:
        client.close()


def test_date_precision_preserves_exact_midnight_and_distinguishes_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex B5 regression: exact midnight timestamps stay 'second', only date-only strings are 'day'."""
    from client_factory.shilu_client import _parse_epoch_us_with_precision

    cases = [
        ("2026-01-01", "day"),
        ("20260101", "day"),
        ("2026-W01-4", "day"),
        ("2026-01-01T00:00:00Z", "second"),
        ("2026-01-01T08:00:00+08:00", "second"),
        (1767225600, "second"),
        ("2026-01-01T00:00:01Z", "second"),
        (None, "unknown"),
    ]
    for raw_ts, expected_prec in cases:
        us, prec = _parse_epoch_us_with_precision(raw_ts)
        assert prec == expected_prec, f"raw={raw_ts!r}: got {prec!r}, expected {expected_prec!r}"
        if expected_prec == "unknown":
            assert us == 0
        else:
            assert us > 0

    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))
    captured: list[dict] = []

    def fake_run(self, user_dir, *args, stdin_text=None, check=True):
        if "import" in args and stdin_text:
            captured.append(json.loads(stdin_text.strip()))
            return json.dumps({"inserted": 1})
        return ""

    monkeypatch.setattr(ShiluClient, "_run", fake_run)
    client = ShiluClient()
    try:
        client.add([{"role": "user", "content": "same text", "timestamp": "2026-01-01"}], "alice", session_key="s1")
        client.add([{"role": "user", "content": "same text", "timestamp": "2026-01-01T00:00:00Z"}], "alice", session_key="s1")
        client.add([{"role": "user", "content": "same text", "timestamp": "2026-01-01T08:00:00+08:00"}], "alice", session_key="s1")
    finally:
        client.close()
    assert len(captured) == 3
    assert captured[0]["records"][0]["private_meta"]["date_precision"] == "day"
    assert captured[1]["records"][0]["private_meta"]["date_precision"] == "second"
    assert captured[0]["idempotency_key"] != captured[1]["idempotency_key"]
    assert captured[0]["version"] == captured[0]["idempotency_key"]
    assert captured[1]["version"] == captured[1]["idempotency_key"]
    assert captured[1]["version"] == captured[2]["version"]
