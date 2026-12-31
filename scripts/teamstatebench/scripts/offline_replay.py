"""Exercise deterministic baselines on all public inputs without a live agent."""
from __future__ import annotations

from pathlib import Path
import tempfile

from teamstatebench import data, paper, protocol, runner
from teamstatebench.study_io import require

ROOT = Path(__file__).resolve().parents[1]


def main():
    _, timelines = paper.plan(ROOT)
    with tempfile.TemporaryDirectory(prefix="tsb-verify-") as work:
        for key in ("none", "oracle", "bm25"):
            system = paper.make_system(ROOT, key)
            job = runner.Runner(system, key, work, paper.CONFIGS[key].model,
                                oracle=key == "oracle", data_root=ROOT / "data")
            seen = set()
            for t in timelines:
                for action, slot in data.steps(t):
                    if action == "write":
                        if slot not in t["tests"] and key == "bm25":
                            job.write_frozen(t, slot)
                        continue
                    task = job.prompts[t["key"], slot]
                    text = job.query(t, slot, task)
                    require((t["id"], slot) not in seen, "Duplicate task")
                    seen.add((t["id"], slot))
                    require(key != "none" or not text, "No Memory included a memory block")
                    msg = protocol.task_message(data.workspace(t), t["repo"], t["slots"][slot]["name"],
                                                task, text, oracle=(key == "oracle"))
                    require(msg.startswith(protocol.ORACLE_INSTRUCTION) == (key == "oracle"),
                            "Inconsistent Oracle instruction")
            require(len(seen) == 205, "Incomplete release")
            print(f"{key}: verified {len(seen)} task inputs on {len(timelines)} timelines")


if __name__ == "__main__":
    main()
