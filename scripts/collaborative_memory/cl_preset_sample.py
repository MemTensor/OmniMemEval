"""Stop the bundled CL-Bench runner after question one in each selected profile."""

import argparse
from pathlib import Path
import sys
import tempfile


def read_sample(bench, batch, job):
    """The full-run report is unavailable at the first checkpoint."""
    folder = bench.location(batch, job)
    harness, model, arm, _ = job
    if harness == "icl":
        traces = bench.read(folder / "state.json")["traces"]
    else:
        traces = bench.rows(folder / "actions.jsonl")
    if (not traces or not traces[-1]["done"] or any(t["done"] for t in traces[:-1])
            or any(t["j"] != 1 or t["qid"] != traces[0]["qid"] for t in traces)):
        raise SystemExit(f"{folder} must contain exactly one completed first question")
    final = traces[-1]
    return dict(harness=harness, model=bench.models[model], arm=arm, qid=final["qid"],
                queries=final["queries"], correct=final["correct"], points=final["points"])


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
    results = [read_sample(bench, batch, job) for job in plan["jobs"]]
    bench.save(batch / "sample.json", results)
    print(f"Single-question checks completed for {len(results)} profiles. See {batch / 'sample.json'}")
    for item in results:
        print(f"{item['harness']} {item['model']} {item['arm']} "
              f"{item['queries']} queries, {item['points']}/15 points, correct={item['correct']}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clbench"))
    import bench

    main(bench)
