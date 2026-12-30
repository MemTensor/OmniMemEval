"""Recompute coverage and scores of the Cortex runs from the per-question records. No model calls."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = {"beam_100k": 400, "beam_10m": 200, "locomo": 1540, "longmemeval_s": 500, "halumem_medium": 3467, "personamem_v2": 5000}


def require(ok, detail):
    if not ok:
        raise SystemExit(f"FAILED {detail}")


def main():
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    require(set(summary) == set(COUNTS), "runs")
    for run, count in COUNTS.items():
        raw = (ROOT / f"{run}.jsonl").read_bytes().replace(b"\r\n", b"\n")
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        require(hashlib.sha256(raw).hexdigest() == summary[run]["records_sha256"], f"{run}: records changed")
        require(len(rows) == count == len({r["id"] for r in rows}), f"{run}: coverage")
        require(all(r["status"] == "success" for r in rows), f"{run}: status")
        types = collections.defaultdict(list)
        for r in rows:
            types[r["type"]].append(r["score"])
            if r.get("items"):
                require(abs(sum(r["items"]) / len(r["items"]) - r["score"]) < 1e-5, f"{run} {r['id']}: rubric")
        for name, scores in types.items():
            require([len(scores), round(100 * sum(scores) / len(scores), 2)] == summary[run]["types"][name], f"{run}: {name}")
        score = round(100 * sum(r["score"] for r in rows) / count, 2)
        require(score == summary[run]["score"], f"{run}: score")
        print(f"{run}: {count} questions, {score:.2f}")


if __name__ == "__main__":
    main()
