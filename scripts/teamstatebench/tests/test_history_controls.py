"""Exercise history controls without downloading the optional tokenizer."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import __main__ as cli, data, runner, systems  # noqa: E402


class ByteEncoder:
    def encode_ordinary(self, text):
        return text.encode()

    def decode(self, tokens, errors):
        return tokens.decode(errors=errors)


@pytest.fixture
def long_context(monkeypatch):
    def load(name):
        assert name == "o200k_base"
        return ByteEncoder()

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=load))
    control, name = cli._system("long-context")
    assert control.volatile and control.limit == 120_000 and name == "long-context"
    return control


def session():
    return dict(
        member="B", name="Blake", date="2026-03-02",
        turns=[
            dict(user="u" * 3001 + " one", events=[
                dict(type="tool_call", command="echo", output="x" * 4200 + " TOOL-END", exit_code=0),
                dict(type="assistant_message", text="REPLY")]),
            dict(user="second", events=[])],
        outcome=dict(branch="feature", commit="MY-COMMIT", files=["a.test"]),
    )


def test_frozen_outputs_and_regular_plugins(long_context):
    s = session()
    ordinary = systems.frozen_messages(systems.get("bm25"), s)
    assert ordinary == data.slot_messages(s)
    assert "TOOL-END" not in "".join(text for _, text in ordinary)
    whole = systems.frozen_messages(long_context, s)
    text = "\n".join(v for _, v in whole)
    for term in (" one", "echo", "TOOL-END", "REPLY", "MY-COMMIT", "a.test"):
        assert term in text
    long_context.write("a", "a-s1", "d", [dict(role=r, content=s) for r, s in whole])
    assert long_context.query("a", "question") == text


def test_sliding_suffix_handles_partial_utf8_and_late_writes(long_context):
    long_context.limit = 5
    for part in ("old\0", "你abc"):
        long_context.write("a", "s", "d", [dict(role="assistant", content=part)])
    assert long_context.query("a", "now") == "abc"
    long_context.write("a", "s2", "d", [dict(role="user", content="z")])
    assert long_context.query("a", "now") == "abc\nz"
    assert not long_context.query("b", "now")


def test_rendered_agent_output_on_resume(tmp_path, long_context):
    path = tmp_path / "turn.jsonl"
    row = dict(type="item.completed", item=dict(type="command_execution", command="cmd",
                                               aggregated_output="x" * 4000 + "END", exit_code=0))
    path.write_text(json.dumps(row) + "\n")
    result = dict(task="Fix it.", files=["example.txt"])
    job = runner.Runner(long_context, "local", tmp_path, "example", data_root=ROOT / "data", only=["click-11"])
    t, = job.timelines()
    dest = tmp_path / t["key"] / "T3"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "turn.jsonl").write_bytes(path.read_bytes())
    (dest / "result.json").write_text(json.dumps(result))
    job._write_step(t, "T3")
    text = job.query(t, "T4", "Next.")
    assert text.count("Fix it.") == 1 and "Next." not in text
    assert "END" in text and "example.txt" in text


def test_credential_filter_and_no_nuls(long_context):
    raw = "first\0\n" + "sk-" + "a" * 26 + "\nlast"
    long_context.write("a", "s1", "d", [dict(role="assistant", content=raw)])
    assert long_context.query("a", "q") == "first\n[REDACTED]\nlast"
