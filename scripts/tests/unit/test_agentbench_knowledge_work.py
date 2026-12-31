from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.domains.knowledge_work import evaluate
from agentbench.summary import classify_failure

REST = "\n\n**DIMENSION SCORES:**\n- Completeness: 3/10\n"


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        # The requested format, first or after other text.
        ("**OVERALL SCORE:** 8.5", 8.5),
        ("# Evaluation: Q3 budget, 2 files submitted\n\n**OVERALL SCORE:** 8.5", 8.5),
        ("The 3 submitted artifacts are complete. " * 10 + "\n\n**OVERALL SCORE:** 9", 9.0),
        # Variations of it.
        ("**OVERALL SCORE: 7**", 7.0),
        ("**OVERALL SCORE:** [8]", 8.0),
        ("**OVERALL SCORE:** **8.5/10**", 8.5),
        ("## Overall Score\n\n8/10", 8.0),
        ("**Overall Score (0-10):** 6", 6.0),
        ("OVERALL SCORE: 0", 0.0),
        ("OVERALL SCORE: 10", 10.0),
        ("OVERALL SCORE: 8.", 8.0),
        ("OVERALL SCORE: 8\n- 3 files", 8.0),
        ("OVERALL SCORE: 1\n- 10 files", 1.0),
        ("OVERALL SCORE: 8 - 2 small issues", 8.0),
        ("**OVERALL SCORE (out of 10):** 1", 1.0),
        ("Final Score: 6.5", 6.5),
        ("**Score:** 7/10", 7.0),
    ],
)
def test_reads_the_overall_score(reply: str, score: float):
    assert evaluate.LLMEvaluator._extract_score(reply + REST) == score


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "",
        "I cannot evaluate this.",
        "The 2 files are fine.",
        "**OVERALL SCORE:** [0-10]",
        "**OVERALL SCORE:** N/A",
        "**OVERALL SCORE:** 85/100",
        "**OVERALL SCORE:** -3",
        "**Accuracy Score:** 7/10",
    ],
)
def test_a_reply_without_an_overall_score_is_an_error(reply: str | None):
    with pytest.raises(ValueError, match="no overall score"):
        evaluate.LLMEvaluator._extract_score(reply)


@pytest.fixture
def grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Grade one deliverable with a judge that gives the reply passed in."""
    monkeypatch.setattr(evaluate, "_evaluator", None)
    monkeypatch.setattr(evaluate, "_evaluator_sig", None)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "Analyst.json").write_text(json.dumps({"evaluation_prompt": "Grade it."}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.md").write_text("done")

    def run(reply: str | None) -> dict:
        def create(self, **kwargs):
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        monkeypatch.setattr("openai.resources.chat.completions.Completions.create", create)
        return evaluate.evaluate_rubric(
            {"occupation": "Analyst"}, workspace, "test-key", meta_prompts_dir=str(prompts)
        )

    return run


def test_a_good_score_after_a_heading_passes(grade):
    result = grade("# Evaluation: Q3 budget, 2 files submitted\n\n**OVERALL SCORE:** 8.5" + REST)
    assert (result["reward"], result["score_raw"], result["cliff_applied"]) == (0.85, 8.5, False)


def test_an_unreadable_reply_is_a_verifier_error(grade):
    result = grade("I cannot evaluate this.")
    assert result["reward"] == 0.0
    assert "score_raw" not in result
    assert classify_failure({"verifier_result": result}, result["reward"]) == "verifier_error"
