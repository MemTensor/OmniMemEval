"""Paid MemOS smoke test on WR-09/T1 with the six original sessions only.

Run with --output /absolute/new-directory. This reports one task under
shortened history, never a complete TeamStateBench timeline or paper result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__:
    from .team_gateway import MODEL, ROOT, gateway
else:
    from team_gateway import MODEL, ROOT, gateway

sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import metrics, paper, score
from teamstatebench.study_io import require, write_json

TIMELINE = "WR-09"
TASK = "T1"
HISTORY = [f"M{i}" for i in range(1, 7)]


class SampleAdapter:
    """Let the official runner construct the messages, query and write-back."""

    whole_session = True

    def __init__(self, memory, audit, timeline):
        self.memory = memory
        self.audit = audit
        self.timeline = timeline
        self.writes = []
        self.recalled = None

    def ingest(self, timeline_id, session_id, date, messages):
        slot = session_id.removeprefix(f"{TIMELINE}-")
        require(timeline_id == self.timeline["key"] and slot in HISTORY + [TASK],
                "Unexpected session in shortened history")
        author = self.timeline["slots"][slot]["name"]
        rows = [dict(m, user_id=author) if m["role"] == "user" else m for m in messages]
        self.memory.add(session_id, rows)
        self.writes.append(slot)

    def query(self, timeline_id, text):
        require(timeline_id == self.timeline["key"] and self.writes == HISTORY,
                "Incomplete or unrelated history")
        require(self.recalled is None, "This sample permits one query only")
        self.recalled = self.memory.search(text).replace("\x00", "")
        require(self.recalled.strip(), "MemOS returned no context for WR-09/T1")
        self.audit.expect_memory(self.recalled)
        return self.recalled


def selection():
    require(Path(paper.__file__).resolve().is_relative_to(ROOT), "Use the bundled TeamStateBench")
    _, (timeline,) = paper.plan(ROOT, TIMELINE)
    before = timeline["order"][:timeline["order"].index(TASK)]
    require(timeline["tests"][0] == TASK and
            [s for s in before if not s.startswith("X")] == HISTORY,
            "Unexpected WR-09 release or task order")
    return timeline


def run(output, timeline, memory, endpoint, audit):
    adapter = SampleAdapter(memory, audit, timeline)
    job = paper.PaperRunner(adapter, "memos", output, MODEL, gateway=endpoint,
                            workers=1, max_containers=1, data_root=ROOT / "data", only=[TIMELINE])
    for slot in HISTORY:
        job.write_frozen(timeline, slot)
    task_folder = output / timeline["key"] / TASK
    try:
        result = job.run_test(timeline, TASK)
    finally:
        write_json(output / "responses.json", audit.rows)

    require(not result["timed_out"] and not result["empty"], "No completed Codex delivery")
    require(result["inject"] == adapter.recalled, "Runner input differs from the MemOS context")
    usage = audit.totals()
    evidence = paper.read(task_folder / "evidence.json")
    require(evidence["completed"] and evidence["input"]["observed_cli"], "Missing CLI input evidence")
    cli = evidence["usage"]
    require(all(type(cli[k]) is int and cli[k] > 0 for k in ("in", "out")),
            "Missing CLI token counts")
    points = score.points_for_result(timeline, TASK, result)
    require(len(points) == 3, "Expected all three WR-09/T1 checks")
    sr, ps = metrics.paper_rates(points)
    job.write_own(timeline, TASK, result, task_folder / "turn.jsonl")
    require(adapter.writes == HISTORY + [TASK], "Incomplete task write-back")
    report = {
        "scope": "Single task with shortened history, not a benchmark result",
        "task": f"{timeline['key']}/{TASK}",
        "history": HISTORY,
        "omitted_history": [s for s in timeline["order"][:timeline["order"].index(TASK)]
                            if s.startswith("X")],
        "space_id": memory.space_id,
        "injected_chars": len(adapter.recalled),
        "observed_in_responses_input": audit.injected,
        "task_usage": usage,
        "codex_usage": cli,
        "usage_matches": (usage["input_tokens"], usage["output_tokens"]) == (cli["in"], cli["out"]),
        "scheduled": len(points),
        "applicable": sum(p["sc"] for p in points),
        "passed": sum(p["ok"] for p in points),
        "sr": float(sr),
        "ps": float(ps),
        "task_written_back": True,
    }
    write_json(output / "checks.json", points)
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New absolute run directory")
    args = parser.parse_args()
    if not args.output.is_absolute() or args.output.exists():
        parser.error("--output must be an absolute path that does not exist")
    from project_memory import ProjectMemory

    timeline = selection()
    paper.check_env(ROOT, [timeline])
    with gateway(os.environ["OPENAI_API_BASE"], os.environ["OPENAI_API_KEY"],
                 os.getenv("TSB_GATEWAY_HOST", "host.lima.internal"),
                 bind=os.getenv("TSB_GATEWAY_BIND", "127.0.0.1"),
                 disable_thinking=os.getenv("TSB_DISABLE_THINKING") == "1") as (endpoint, audit):
        args.output.mkdir(mode=0o700, parents=True)
        memory = ProjectMemory("teamstatebench", args.output)
        summary = run(args.output, timeline, memory, endpoint, audit)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
