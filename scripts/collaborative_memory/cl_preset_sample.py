"""Stop the bundled CL-Bench runner after question one in each selected profile."""

import argparse
from pathlib import Path
import sys
import tempfile


def main(bench, argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--models", required=True, choices=bench.models, nargs="+")
    parser.add_argument("--harnesses", required=True, choices=bench.kinds, nargs="+")
    parser.add_argument("--arms", required=True, choices=bench.labels, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plan", action="store_true", help="Preview without data, Docker or model calls")
    args = parser.parse_args(argv)
    if args.workers < 1 or len(set(args.harnesses)) != len(args.harnesses):
        parser.error("Use positive workers and select each harness once")
    args.k = args.stop_after = 1
    plan = bench.makeplan(args)
    print(f"{len(plan['jobs'])} question(s), first question of run 0 in each profile.", flush=True)
    for harness, model, arm, _ in plan["jobs"]:
        print(bench.kinds[harness], bench.models[model], arm, flush=True)
    if args.plan:
        return

    # The native checkpoint is absolute. Reusing a batch already past Q1 can run Q2-Q40.
    parent = bench.ROOT / "runs"
    parent.mkdir(exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="sample-", dir=parent))
    args.batch = batch.name
    print(f"Paid single-question checks under {batch}", flush=True)
    bench.run(batch, plan, args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clbench"))
    import bench

    main(bench)
