"""Recompute coverage and scores of the Cortex runs from the per-question records, then check each answer against its
published hash and each score against what the judge returned. No model calls."""
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = {"beam_100k": 400, "beam_10m": 200, "locomo": 1540, "longmemeval_s": 500, "halumem_medium": 3467, "personamem_v2": 5000}


def require(ok, detail):
    if not ok:
        raise SystemExit(f"FAILED {detail}")


def tau_b(ref, pred):
    """Kendall tau-b as in scripts/beam/beam_eval.py."""
    n = len(ref)
    if n < 2:
        return 1.0
    same = other = ties_ref = ties_pred = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ref[i] - ref[j], pred[i] - pred[j]
            ties_ref += a == 0
            ties_pred += b == 0
            if a and b:
                same, other = same + ((a > 0) == (b > 0)), other + ((a > 0) != (b > 0))
    pairs = n * (n - 1) // 2
    below = ((pairs - ties_ref) * (pairs - ties_pred)) ** 0.5
    return (same - other) / below if below else 0.0


def event_ordering(positions):
    """The score the harness computes from the positions the judge found (-1: the event is not in the answer)."""
    found = [(i, p) for i, p in enumerate(positions) if p > 0]
    coverage = len(found) / len(positions)
    if len(found) < 2:
        return coverage * 0.5
    return max(0.0, (tau_b([i for i, _ in found], [p for _, p in found]) + 1) / 2) * coverage


def from_judge(row):
    if "predicted" in row:
        require({row["predicted"], row["reference"]} <= {"(a)", "(b)", "(c)", "(d)"}, f"{row['id']}: choice")
        return int(row["predicted"] == row["reference"])
    judge = row["judge"]
    if "label" in judge:
        require(judge["label"] in ("CORRECT", "WRONG"), f"{row['id']}: label")
        return int(judge["label"] == "CORRECT")
    if judge["method"] == "per_rubric_item":
        require([i["item"] for i in judge["items"]] == list(range(1, len(judge["items"]) + 1)), f"{row['id']}: items")
        return sum(i["score"] for i in judge["items"]) / len(judge["items"])
    require(judge["method"] == "kendall_tau_b", f"{row['id']}: method")
    return event_ordering(judge["positions"])


def answers(run, rows):
    """answers/<run>.jsonl: the same questions in the same order, with the final answer and what the judge returned."""
    expected = json.loads((ROOT / "answers" / "summary.json").read_text(encoding="utf-8"))[run]
    raw = (ROOT / "answers" / f"{run}.jsonl").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == expected["sha256"], f"{run}: answers changed")
    said = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    require(len(said) == expected["lines"] == len(rows), f"{run}: answers coverage")
    for row, record in zip(said, rows):
        name = f"{run} {record['id']}"
        require(row["id"] == record["id"] and row["score"] == record["score"], f"{name}: answer line")
        text = row["predicted"] if "predicted" in row else row["answer"]
        require(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] == record["answer_sha256"], f"{name}: answer hash")
        require(abs(from_judge(row) - record["score"]) < 1e-5, f"{name}: score does not follow from the judge output")
        if record.get("items"):
            require([i["score"] for i in row["judge"]["items"]] == record["items"], f"{name}: rubric items")
    return said


def judge_replay(run, said):
    """judge_replay/<run>.jsonl: a second marking of the same answers, made later, with the literal reply of the judge.
    The scores are those of the first marking; this only reports how far the second agrees with it."""
    expected = json.loads((ROOT / "judge_replay" / "summary.json").read_text(encoding="utf-8")).get(run)
    if expected is None:
        return ""
    raw = (ROOT / "judge_replay" / f"{run}.jsonl").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == expected["sha256"], f"{run}: judge replay changed")
    again = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    require(len(again) == expected["lines"] == len(said), f"{run}: judge replay coverage")
    for row, first in zip(again, said):
        name = f"{run} {first['id']}"
        require(row["id"] == first["id"] and row["first"] == first["judge"]["label"], f"{name}: judge replay line")
        require(len(row["calls"]) == 1, f"{name}: one judge call")
        label = re.search(r'\{\s*"label"\s*:\s*["\']([^"\']*)["\']\s*\}', row["calls"][0]["reply"])  # as utils/nlp_metrics.py reads it
        require(label and label.group(1).strip().upper() == row["replay"], f"{name}: label of the reply")
    same = sum(row["replay"] == row["first"] for row in again)
    require(same == expected["same_as_first"], f"{run}: judge replay agreement")
    return f"; judge replay: {same} of {len(again)} labels as in the first marking"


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
        replay = judge_replay(run, answers(run, rows))
        print(f"{run}: {count} questions, {score:.2f}; answers match their hashes, scores follow from the judge output{replay}")


if __name__ == "__main__":
    main()
