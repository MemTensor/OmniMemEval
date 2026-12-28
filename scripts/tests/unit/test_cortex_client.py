"""Offline Cortex protocol checks. No installed binary, corpus or model required."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from client_factory import SUPPORTED_LIBS, create_client
from utils.streaming import delete_user_data


class FakeCortex:
    """Capture the CLI boundary and answer with synthetic receipts and packs."""

    def __init__(self, root):
        self.root = root
        self.adds = {}
        self.packs = []
        self.version = b"cortex 0.9.3\n"
        self.config = {}
        self.corrupt = None

    def __call__(self, argv, *, env, cwd, **kwargs):
        assert "OPENAI_API_KEY" not in env
        assert "CORTEX_INHERITED_TOKEN" not in env
        assert not kwargs.get("shell")
        assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["timeout"] > 0
        for name in ("HOME", "USERPROFILE", "XDG_DATA_HOME", "APPDATA", "TEMP"):
            assert Path(env[name]) == Path(cwd)
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, self.version, b"")

        data, db = Path(env["CORTEX_DATA_DIR"]), Path(env["CORTEX_DB_PATH"])
        for path in (data, db, Path(cwd)):
            assert path.resolve().is_relative_to(self.root.resolve())
        if "--print-config" in argv:
            result = {
                "data_dir": str(data), "db_path": str(db),
                "event_log_path": str(data / "events.jsonl"), **self.config,
            }
        elif "init" in argv:
            data.mkdir(exist_ok=True, parents=True)
            db.touch()
            result = {}
        else:
            assert "--json" in argv
            command = argv[argv.index("object") + 1]
            workspace = argv[argv.index("--workspace-id") + 1]
            if command == "add":
                assert argv[argv.index("--sensitivity") + 1] == "public"
                source = Path(argv[argv.index("--file") + 1])
                assert source.resolve().is_relative_to(self.root.resolve())
                payload = source.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                obj = "obj_" + hashlib.sha256(str(source).encode()).hexdigest()[:26]
                action = "unchanged" if obj in self.adds else "created"
                self.adds[obj] = (db, workspace, payload)
                receipt = {
                    "object_id": obj, "content_sha256": digest,
                    "version": 1, "disposition": action, "passage_count": payload.count(b"\n"),
                    "extraction_status": "complete",
                }
                report = {"sensitivity": "public", "receipt": receipt}
            else:
                assert command == "context-pack"
                assert "--transcript-jsonl" in argv and "--session-rank" in argv
                self.packs.append(argv)
                report = self.pack(db, workspace, int(argv[argv.index("--max-context-chars") + 1]))
            report["authority"] = "untrusted_candidate"
            if self.corrupt:
                self.corrupt(report)
            result = {
                "command": "cortex.object." + command, "exit_code": 0,
                "outcome": "ok", "report": report,
            }
        return subprocess.CompletedProcess(argv, 0, json.dumps(result).encode(), b"")

    def pack(self, db, workspace, limit):
        context, citations = b"", []
        total = 0
        for obj, (path, scope, payload) in self.adds.items():
            if path != db or scope != workspace:
                continue
            digest = hashlib.sha256(payload).hexdigest()
            for ordinal, line in enumerate(payload.splitlines()):
                total += 1
                if len(context.decode()) + bool(context) + len(line.decode()) > limit:
                    continue
                if context:
                    context += b"\n"
                start = len(context)
                context += line
                citations.append({
                    "object_id": obj, "content_sha256": digest,
                    "version": 1, "ordinal": ordinal, "snapshot_sha256": digest,
                    "context_start_byte": start, "context_end_byte": len(context),
                    "selection_rank": total,
                })
        # Newest first in the ranking, oldest first in the rendered pack.
        # Ranks include excluded passages that were too large to fit.
        for citation in citations:
            citation["selection_rank"] = total - citation["selection_rank"]
        return {
            "schema": "cortex.source_object_context_pack.v1", "workspace_id": workspace,
            "custody": "verified_extracted_snapshot", "search_mode": "session_rank",
            "context": context.decode(), "context_chars": len(context.decode()),
            "max_context_chars": limit, "citations": citations,
        }


@pytest.fixture
def cli(monkeypatch, tmp_path):
    executable = tmp_path / "fake cortex.exe"
    executable.touch(mode=0o700)
    backend = FakeCortex(tmp_path / "scratch")
    monkeypatch.setenv("CORTEX_CLI", str(executable))
    monkeypatch.setenv("CORTEX_SCRATCH_DIR", str(backend.root))
    monkeypatch.delenv("CORTEX_MAX_CHARS", raising=False)
    monkeypatch.setenv("CORTEX_DB_PATH", str(tmp_path / "must-not-use"))
    monkeypatch.setenv("CORTEX_INHERITED_TOKEN", "must-not-forward")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-forward")
    monkeypatch.setattr(subprocess, "run", backend)
    return backend


@pytest.mark.parametrize("key,value", [
    ("CORTEX_CLI", ""), ("CORTEX_CLI", "cortex"),
    ("CORTEX_SCRATCH_DIR", ""), ("CORTEX_SCRATCH_DIR", "relative"),
    ("CORTEX_MAX_CHARS", "0"), ("CORTEX_MAX_CHARS", "36001"), ("CORTEX_MAX_CHARS", "8k"),
])
def test_required_paths_and_budget(cli, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        create_client("cortex")


def test_wrong_cli_version(cli):
    cli.version = b"cortex 0.9.0\n"
    with pytest.raises(ValueError, match="0.9.3"):
        create_client("cortex")


def test_cli_error_does_not_expose_provider_output(cli, monkeypatch):
    client = create_client("cortex")
    client.add([{"role": "user", "content": "hello"}], "u", session_id="s")
    failed = subprocess.CompletedProcess([], 5, b"private stdout", b"private stderr")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=failed))
    with pytest.raises(RuntimeError, match="exit code 5") as error:
        client.search("private question", "u")
    assert "private" not in str(error.value)


def test_unowned_directory_is_preserved(cli):
    cli.root.mkdir()
    sentinel = cli.root / "unrelated"
    sentinel.write_bytes(b"keep")
    with pytest.raises((ValueError, RuntimeError)):
        create_client("cortex")
    assert sentinel.read_bytes() == b"keep"
    assert not cli.adds


def test_stray_config_prevents_ingestion(cli):
    cli.config["db_path"] = str(cli.root.parent / "unexpected.db")
    with pytest.raises((ValueError, RuntimeError)):
        create_client("cortex").add([{"role": "user", "content": "hello"}], "u", session_id="s")
    assert not cli.adds
    cli.config.clear()
    create_client("cortex").add([{"role": "user", "content": "hello"}], "u", session_id="s")
    assert len(cli.adds) == 1


def test_user_scoped_cleanup_preserves_other_store_across_clients(cli):
    assert "cortex" in SUPPORTED_LIBS
    writer = create_client("cortex")
    a, b = "User", "user"
    for user, text in ((a, "summer"), (b, "winter")):
        writer.add([{"role": "user", "content": text}], user, session_id="same")
    db_a, db_b = [entry[0] for entry in cli.adds.values()]
    assert db_a != db_b and db_a.is_file() and db_b.is_file()
    reader = create_client("cortex")
    assert reader.search("season?", a) == ["user: summer"]
    assert reader.search("season?", b) == ["user: winter"]
    assert "36000" in cli.packs[-1]
    for _ in range(2):
        assert delete_user_data("cortex", reader, a) == (True, None)
    assert not db_a.exists() and db_b.is_file()
    assert reader.search("season?", a) == []
    assert create_client("cortex").search("season?", b) == ["user: winter"]


def test_failed_clear_blocks_stale_reads_and_writes_until_cleanup(cli, monkeypatch):
    client = create_client("cortex")
    msg = [{"role": "user", "content": "stale"}]
    client.add(msg, "u", session_id="s")
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", Mock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            delete_user_data("cortex", client, "u")
    with pytest.raises(RuntimeError):
        client.search("old?", "u")
    with pytest.raises(RuntimeError):
        client.add(msg, "u", session_id="new")
    assert delete_user_data("cortex", client, "u") == (True, None)
    assert client.search("old?", "u") == []


def test_ordinal_rank_budget_and_utf8_byte_ranges(cli, monkeypatch):
    monkeypatch.setenv("CORTEX_MAX_CHARS", "2048")
    client = create_client("cortex")
    stamp = "2024-05-01T03:04:05+00:00"
    client.add([
        {"role": "user", "content": "Café ☕", "has_answer": True},
        {"role": "assistant", "content": "A 桃 tree"},
    ], "u", session_id="s", timestamp=stamp)
    _, _, payload = next(iter(cli.adds.values()))
    assert [json.loads(line) for line in payload.splitlines()] == [
        {"date": stamp, "role": "user", "text": "Café ☕"},
        {"date": stamp, "role": "assistant", "text": "A 桃 tree"},
    ]
    query = "--help with spaces"
    expected = [f"[{stamp}] user: Café ☕", f"[{stamp}] assistant: A 桃 tree"]
    assert client.search(query, "u", 1) == expected[1:]
    assert client.search(query, "u", 2) == expected
    hit, = client.search_with_citations(query, "u", 1)
    assert hit["session_id"] == "s" and hit["citation"]["ordinal"] == 1
    assert "--query=" + query in cli.packs[-1]
    assert "2048" in cli.packs[-1]
    with pytest.raises(ValueError):
        client.search(query, "u", 0)


def test_top_k_counts_available_passages_when_global_ranks_have_gaps(cli, monkeypatch):
    monkeypatch.setenv("CORTEX_MAX_CHARS", "2048")
    client = create_client("cortex")
    client.add([{"role": "user", "content": text} for text in ("early", "x" * 3000, "late")],
               "u", session_id="s")
    hits = client.search_with_citations("when?", "u", 2)
    assert [hit["citation"]["selection_rank"] for hit in hits] == [2, 0]
    assert [hit["text"] for hit in hits] == ["user: early", "user: late"]
    assert client.search("when?", "u", 1) == ["user: late"]


@pytest.mark.parametrize("content", ["abc " * 20_000, '  💡"\\\n' * 12_000])
def test_long_turns_are_split_losslessly_under_native_limits(cli, content):
    stamp = "2024-05-01T03:04:05+00:00"
    create_client("cortex").add(
        [{"role": "assistant", "content": content}], "u", session_id="s", timestamp=stamp,
    )
    _, _, payload = next(iter(cli.adds.values()))
    lines = payload.splitlines()
    assert len(lines) > 1
    assert all(len(line) <= 64 * 1024 and len(line.decode()) <= 36_000 for line in lines)
    records = [json.loads(line) for line in lines]
    assert all(row["role"] == "assistant" and row["date"] == stamp for row in records)
    assert "".join(row["text"] for row in records) == content


def test_embedded_byte_order_mark_is_escaped_but_text_is_preserved(cli):
    content = "before\ufeffafter\ufeff"
    client = create_client("cortex")
    client.add([{"role": "user", "content": content}], "u", session_id="s")
    payload = next(cli.root.glob("u-*/*.txt")).read_bytes()
    assert b"\\ufeff" in payload and "\ufeff".encode() not in payload
    assert json.loads(payload)["text"] == content
    assert client.search("before", "u") == ["user: " + content]


def test_replayed_session_is_idempotent_and_changed_payload_is_rejected(cli):
    for action in ("created", "unchanged"):
        result = create_client("cortex").add([{"role": "user", "content": "a"}], "u", session_id="s1")
        assert result["disposition"] == action
    with pytest.raises((ValueError, RuntimeError)):
        create_client("cortex").add([{"role": "user", "content": "b"}], "u", session_id="s1")
    assert len(cli.adds) == 1


def test_truncated_receipt_is_rejected_and_same_payload_can_retry(cli):
    client = create_client("cortex")
    messages = [{"role": "user", "content": "hello"}]
    cli.corrupt = lambda report: report["receipt"].update(passage_count=0)
    with pytest.raises(RuntimeError):
        client.add(messages, "u", session_id="s")
    cli.corrupt = None
    client.add(messages, "u", session_id="s")
    assert client.search("hello", "u") == ["user: hello"]


@pytest.mark.parametrize("corrupt", [
    lambda report: report.update(workspace_id="wrong"),
    lambda report: report.update(context_chars=0),
    lambda report: report.update(context=report["context"].replace("hello", "other")),
    lambda report: report.update(max_context_chars=36001),
    lambda report: report["citations"][0].update(selection_rank=1),
    lambda report: report["citations"][0].update(context_end_byte=999999),
    lambda report: report["citations"][0].update(content_sha256="0" * 64),
])
def test_invalid_pack_is_a_failure_not_an_empty_result(cli, corrupt):
    client = create_client("cortex")
    client.add([{"role": "user", "content": "hello"}], "u", session_id="s")
    cli.corrupt = corrupt
    with pytest.raises((ValueError, RuntimeError)):
        client.search("hello", "u")
