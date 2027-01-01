"""Verify the two published score ledgers offline. Optionally check the official inputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key: {key}")
        result[key] = value
    return result


def dataset_ids(root, name, summary):
    data = (root / summary["dataset"]).read_bytes()
    require(sha256(data).hexdigest() == summary["dataset_sha256"], f"{name}: unexpected dataset")
    source = json.loads(data)
    if name == "longmemeval_s":
        return [(q["question_id"], q["question_type"]) for q in source]
    return [(f"{chat['sample_id']}:{i}", q["category"])
            for chat in source for i, q in enumerate(chat["qa"]) if q["category"] in (1, 2, 3, 4)]


def verify(root, name, summary):
    # Normalize Git's checkout line endings before checking the published LF digest.
    raw = (HERE / f"{name}.jsonl").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == summary["records_sha256"], f"{name}: record digest mismatch")
    rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    fields = {"question_id", "correct", "category"}
    if name == "locomo":
        fields.add("split")
    seen = set()
    totals, hits = Counter(), Counter()
    for row in rows:
        require(set(row) == fields and type(row["correct"]) is bool, f"{name}: invalid score record")
        qid = row["question_id"]
        require(isinstance(qid, str) and qid and qid not in seen, f"{name}: invalid or duplicate ID")
        seen.add(qid)
        cat = row["category"]
        if name == "locomo":
            require(type(cat) is int and 1 <= cat <= 4, "unexpected LoCoMo category")
            require(row["split"] in ("practice", "kept"), "unexpected LoCoMo split")
            groups = [str(cat), row["split"], "overall"]
        else:
            require(cat in summary["categories"], "unexpected LongMemEval category")
            groups = [cat, "overall"]
        totals.update(groups)
        if row["correct"]:
            hits.update(groups)
    expected = {**summary["categories"], **summary.get("splits", {}), "overall": summary["overall"]}
    require(set(totals) == set(expected), f"{name}: incomplete groups")
    if root is not None:
        pairs = [(r["question_id"], r["category"]) for r in rows]
        require(pairs == dataset_ids(root, name, summary), f"{name}: input ID, order or category mismatch")
    for group, counts in expected.items():
        require([hits[group], totals[group]] == counts, f"{name}: mismatch in {group}")
        print(f"{name} {group}: {hits[group]}/{totals[group]} ({100 * hits[group] / totals[group]:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="OmniMemEval data directory with both original files")
    args = parser.parse_args()
    results = json.loads((HERE / "summary.json").read_bytes(), object_pairs_hook=unique)
    for benchmark in ("longmemeval_s", "locomo"):
        verify(args.data_dir, benchmark, results[benchmark])
    if args.data_dir is None:
        print("Checked ledgers only. Use --data-dir to check dataset identity and coverage.")
