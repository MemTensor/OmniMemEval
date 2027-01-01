"""BrowseComp-Plus: what the judge did not grade is not a wrong answer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agentbench.domains import create_domain  # noqa: E402
from agentbench.domains.information_retrieval import browsecomp_plus, judge  # noqa: E402
from agentbench.summary import build_summary  # noqa: E402

TASK = {"name": "q1", "problem": "Which city?", "answer": "Paris"}
YES, NO, UNREADABLE = "correct: yes", "correct: no", "I cannot decide."
DOWN = RuntimeError("judge is down")


@pytest.fixture
def verify(tmp_path, monkeypatch):
    """Grade one answer with a scripted judge reply; ``None`` means no judge is set up."""
    monkeypatch.setattr("openai.OpenAI", lambda **_: None)

    def run(answer: str, reply) -> dict:
        def complete(*_, **__):
            if isinstance(reply, Exception):
                raise reply
            message = type("Message", (), {"content": reply})
            return type("Response", (), {"choices": [type("Choice", (), {"message": message})]})

        config = {} if reply is None else {"judge": {"model": "m", "api_base": "http://judge"}}
        monkeypatch.setattr(browsecomp_plus, "_cfg", lambda: config)
        monkeypatch.setattr(judge, "_call_chat_completion_compat", complete)
        response = f"Exact Answer: {answer}" if answer else ""
        return _domain().verify(TASK, {}, tmp_path, agent_result={"response": response})

    return run


def _domain():
    return create_domain("information_retrieval", {})


def test_judge_accuracy_covers_the_judged_answers_only(verify):
    results = [
        verify("Paris, France", YES), verify("Paris, France", YES), verify("Paris, France", YES),
        verify("Rome", NO),
        verify("Paris, France", DOWN), verify("Paris", UNREADABLE),
    ]
    assert _domain().aggregate_metrics(results) == {
        "judge_accuracy": 75.0, "not_judged": 2, "exact_match_accuracy": 16.67, "total": 6,
    }
    # The reward still falls back to the exact match.
    assert [r["reward"] for r in results] == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]


def test_metrics_are_unchanged_when_every_answer_is_judged(verify):
    results = [verify("Paris, France", YES), verify("Rome", NO)]
    assert _domain().aggregate_metrics(results) == {
        "judge_accuracy": 50.0, "exact_match_accuracy": 0.0, "total": 2,
    }


@pytest.mark.parametrize("reply", [None, DOWN])
def test_no_judge_accuracy_without_a_verdict(verify, reply):
    results = [verify("Paris", reply), verify("Rome", reply), {"reward": 0.0}]
    assert _domain().aggregate_metrics(results) == {
        "not_judged": 2, "exact_match_accuracy": 33.33, "total": 3,
    }


@pytest.mark.parametrize("failed", ["before verification", "without an answer"])
def test_a_failed_agent_run_is_still_wrong(verify, failed):
    lost = {"reward": 0.0} if failed == "before verification" else verify("", DOWN)
    assert _domain().aggregate_metrics([verify("Paris, France", YES), lost]) == {
        "judge_accuracy": 50.0, "exact_match_accuracy": 0.0, "total": 2,
    }


def test_no_answer_and_no_judge_is_not_judged(verify):
    assert verify("", None)["judge_correct"] is None


def test_the_report_shows_the_answers_that_were_not_judged(verify, tmp_path):
    for name, reply in (("a", YES), ("b", DOWN)):
        folder = tmp_path / "phase" / f"{name}__trial_1"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps({
            "task_name": name, "trial": 1, "verifier_result": verify("Paris, France", reply),
        }))
    build_summary(tmp_path / "phase", domain=_domain())
    report = (tmp_path / "phase" / "report.md").read_text()
    assert "- `judge_accuracy`: 100.0\n- `not_judged`: 1\n" in report
