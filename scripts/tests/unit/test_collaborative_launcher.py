"""Exercise both bundled plan commands without starting models or Docker."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from collaborative_memory import cl_preset_sample

LAUNCH = Path(__file__).resolve().parents[2] / "run_collaborative_eval.sh"


def run(*args):
    return subprocess.run([str(LAUNCH), *args], capture_output=True, text=True,
                          env={**os.environ, "PYTHON": sys.executable})


@pytest.mark.parametrize("args,expected", [
    (["teamstatebench", "plan", "--memory", "bm25", "--timelines", "WR-09"], "6 distinct tasks"),
    (["teamstatebench", "smoke", "--memory", "none", "grep", "--plan"], "2 task(s)"),
    (["clbench", "plan", "--k", "1"], "560"),
    (["clbench", "smoke", "--models", "ds", "luna", "--harnesses", "codex", "icl", "claude",
      "--arms", "none", "full", "native", "--plan"], "14 question(s)"),
])
def test_preview(args, expected):
    result = run(*args)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


@pytest.mark.parametrize("option", ["--k=2", "--stop-after=40", "--stop=2", "--batch=old"])
def test_cl_smoke_refuses_larger_or_existing_run(option):
    result = run("clbench", "smoke", "--models", "ds", "--harnesses", "icl", "--arms", "none",
                 "--plan", option)
    assert result.returncode == 2


def test_each_check_has_new_batch_and_stops_at_one(tmp_path):
    batches = []

    def run_batch(batch, plan, args):
        assert args.k == args.stop_after == 1
        assert batch.name == args.batch and not list(batch.iterdir())
        batches.append(batch)

    bench = SimpleNamespace(ROOT=tmp_path, models={"test": "local"}, kinds={"icl": "ICL"},
                            labels={"none": "None"}, run=run_batch,
                            makeplan=lambda args: {"jobs": [("icl", "test", "none", 0)]})
    for _ in range(2):
        cl_preset_sample.main(bench, ["--harnesses", "icl", "--arms", "none", "--models", "test"])
    assert len(set(batches)) == 2
