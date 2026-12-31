"""Exercise the official environment with synthetic actions, without model calls."""

import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import luna_tools
import native
from formatting import as_tools, validate
from harness import events_for_message, usage
from report import excel, markdown, summary
from settings import pairs, ROOT, VENDOR, read
from tool_budget import maybe_close_tools


def check():
    import os

    os.chdir(VENDOR)
    from src.interface import Response
    from src.systems.utils.structured_output import schema_to_prompt_instruction
    from src.tasks.database_exploration import task as mod

    from evaluate import action_from

    assert Path(mod.__file__).resolve().is_relative_to(VENDOR)
    ref = read(ROOT / "reference/order.json")
    assert "You MUST respond with valid JSON" in schema_to_prompt_instruction(
        mod.DatabaseAction
    )
    assert action_from('{"action":"ANSWER","content":"7"}').content == "7"
    inputs = as_tools(
        [
            dict(role=r, content=t)
            for r, t in [
                ("user", "Example"),
                ("assistant", "QUERY: SELECT 1"),
                ("user", "1"),
                ("assistant", "ANSWER: 1"),
                ("user", "CORRECT!"),
            ]
        ]
    )
    assert validate(inputs) == 2 and [x["role"] for x in inputs] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert not native.previous("") and native.previous("verdict").startswith(
        "FEEDBACK FROM PREVIOUS ACTION: verdict"
    )
    wire = events_for_message(
        json.dumps(
            dict(
                model="deepseek-v4.1-flash-1017",
                content=[dict(type="text", text="ok")],
                usage=dict(
                    input_tokens=5,
                    output_tokens=2,
                    cache_read_input_tokens=3,
                    cache_creation_input_tokens=1,
                ),
            )
        )
    )
    assert usage(wire)["n_in"] == 9 and usage(wire)["n_out"] == 2
    adapted = luna_tools.request(
        dict(
            model="gpt-6-luna",
            messages=[dict(role="user", content="Q")],
            tools=[
                dict(name="Read", description="read", input_schema={"type": "object"})
            ],
        )
    )
    assert adapted["tools"][0]["name"] == "Read"
    with tempfile.TemporaryDirectory() as temp:
        h = SimpleNamespace(question=1, action=1, native=True, out=Path(temp))
        for i in range(33):
            payload = dict(messages=[dict(role="user", content="Q")], tools=["Read"])
            maybe_close_tools(h, payload, False)
            assert bool(payload.get("tools")) == (i < 32)
        # Exercise all report groups with synthetic rounds, without running a model.
        records = [
            dict(harness=h, arm=a, model=m, run=i, points=10 * i, correct=i,
                 usd=0, tokens=100 * i)
            for h, a in pairs
            for m in ("ds", "luna")
            for i in (1, 2)
        ]
        table = summary(records, ["ds", "luna"], pairs, 2)
        assert len(table) == len(pairs)
        for row in table:
            assert row["平均 Reward"] == 30 / 1200
            assert row["答对率"] == 3 / 80
            assert row["Tokens"] == 600
        assert len(markdown(table).splitlines()) == len(pairs) + 2
        excel(Path(temp) / "check.xlsx", [("主表", table)])
    for i in range(5):
        task = mod.DatabaseExploration(schedule="default", run_index=i)
        try:
            q = task.reset()
            assert task.max_queries_per_question == 15 and len(task.instances) == 40
            assert [str(x["question_id"]) for x in task.instances] == [
                v["qid"] for v in ref[str(i)]
            ]
            for j in range(40):
                assert q.instance_index == j and task._drift_applied == (j >= 20)
                assert (
                    hashlib.sha256(q.prompt.encode()).hexdigest()
                    == ref[str(i)][j]["prompt_sha256"]
                )
                if j in (0, 20):
                    result = task.step(
                        Response(
                            action=mod.DatabaseAction(
                                action="QUERY", content="SELECT 1"
                            )
                        )
                    )
                    assert (
                        not result.observation.instance_complete
                        and "ERROR:" not in result.observation.content
                    )
                result = task.step(
                    Response(
                        action=mod.DatabaseAction(
                            action="ANSWER", content="__offline_check__"
                        )
                    )
                )
                assert result.observation.instance_complete
                q = result.next_query
            assert result.done
            metrics = task.evaluate().metrics
            assert (
                metrics["total_questions"] == 40
                and metrics["total_queries"] == 2
                and metrics["score"] == 0
            )
        finally:
            task.evaluate()
    print(
        "自检通过。官方题序和每题首步题面 5 × 40，切库前后 SQL，工具配对、限次、用量、报表汇总与 Excel 均通过。未调用模型。"
    )
