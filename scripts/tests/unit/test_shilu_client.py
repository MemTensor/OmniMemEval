"""Offline unit tests for the Shilu User Memory adapter."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from client_factory import SUPPORTED_LIBS, create_client
from client_factory.shilu_client import (
    _TAG_FILENAME,
    ShiluClient,
    _parse_epoch_us,
    _user_dir_name,
)
from utils.ingest_helpers import _CHAT_TIME_LIBS, _SESSION_KEY_LIBS, inject_time, session_id_kwargs
from utils.search_helpers import DEFAULT_SEARCH_DISPATCH, dispatch_search
from utils.streaming import delete_user_data


def _make_fake_binary(tmp_path: Path) -> Path:
    """Create a tiny executable stub for offline tests without the Rust binary."""
    script = tmp_path / "fake-shilu"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_registration_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

    assert "shilu" in SUPPORTED_LIBS
    assert "shilu" in DEFAULT_SEARCH_DISPATCH
    assert "shilu" in _CHAT_TIME_LIBS
    assert "shilu" in _SESSION_KEY_LIBS

    client = create_client("shilu")
    assert isinstance(client, ShiluClient)
    assert client.binary == str(fake_bin.resolve())

    msgs = [{"role": "user", "content": "hi"}]
    from datetime import datetime, timezone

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
    assert _parse_epoch_us(1768035600) == 1768035600_000_000
    assert _parse_epoch_us(None) == 0
    assert _parse_epoch_us("not-a-date") == 0


def test_add_search_delete_and_user_isolation_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    monkeypatch.setenv("SHILU_BINARY", str(fake_bin))
    monkeypatch.setenv("SHILU_STORE_DIR", str(tmp_path / "stores"))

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
            for line in (input or "").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw = rec["text"].encode("utf-8")
                sha = hashlib.sha256(raw).hexdigest()
                tag = hashlib.sha256(rec["logical"].encode("utf-8")).hexdigest()
                tags.append(tag)
                if not any(i["idem"] == rec["idempotency_key"] for i in items):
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
            for line in (input or "").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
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
