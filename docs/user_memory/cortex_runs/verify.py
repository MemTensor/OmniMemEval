"""Recompute Cortex coverage, accuracy and answer token averages with no model calls."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUTS = {
    "lme": ("longmemeval/longmemeval_s_cleaned.json",
            "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"),
    "locomo": ("locomo/locomo10.json",
               "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"),
}
COUNTS = {
    "lme": {"single-session-user": 70, "single-session-assistant": 56,
            "single-session-preference": 30, "temporal-reasoning": 133,
            "multi-session": 133, "knowledge-update": 78},
    "locomo": {"4": 841, "1": 282, "2": 321, "3": 96},
}
MODELS = {"answer": "gpt-4.1-mini-2025-04-14", "judge": "gpt-4o-mini-2024-07-18"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    out = {}
    for key, item in pairs:
        require(key not in out, "duplicate JSON key")
        out[key] = item
    return out


def dataset(data, track):
    """Read only a file with the declared upstream checksum."""
    filename, digest = INPUTS[track]
    source = (Path(data) / filename).read_bytes()
    require(sha256(source).hexdigest() == digest, f"{track}: incorrect original file")
    return json.loads(source)


def expected(source, track):
    if track == "lme":
        return [(q["question_id"], q["question_type"]) for q in source]
    return [(f"{group['sample_id']}:{j}", q["category"])
            for group in source for j, q in enumerate(group["qa"]) if q["category"] in (1, 2, 3, 4)]


def aggregate(rows, track):
    hits, counts, seen = Counter(), Counter(), set()
    for row in rows:
        require(set(row) == {"question_id", "category", "correct"}, "unexpected record fields")
        qid, category = row["question_id"], row["category"]
        require(isinstance(qid, str) and qid and qid not in seen, "empty or duplicate question ID")
        seen.add(qid)
        require(type(category) is (int if track == "locomo" else str), "invalid category type")
        require(type(row["correct"]) is bool, "missing or non-Boolean judgment")
        counts[str(category)] += 1
        hits[str(category)] += int(row["correct"])
    require(dict(counts) == COUNTS[track], f"{track}: unexpected category counts")
    return {"categories": {k: [hits[k], counts[k]] for k in COUNTS[track]},
            "overall": [sum(hits.values()), sum(counts.values())]}


def check_usage(stage, usage, total):
    require(usage["model"] == MODELS[stage], "unexpected model snapshot")
    counts = ("attempts", "completed_calls", "prompt_tokens", "cached_tokens",
              "completion_tokens", "cost_nano_usd", "upper_nano_usd",
              "failed_attempts", "timed_out_attempts")
    for key in counts:
        require(type(usage[key]) is int and usage[key] >= 0, f"{stage}: invalid {key}")
    require(usage["completed_calls"] >= total, f"{stage}: incomplete calls")
    require(usage["attempts"] == usage["completed_calls"] + usage["failed_attempts"],
            "inconsistent call counts")
    require(usage["timed_out_attempts"] <= usage["failed_attempts"], "invalid timeout count")
    require(usage["prompt_tokens"] >= usage["completed_calls"]
            and usage["cached_tokens"] <= usage["prompt_tokens"], "invalid input tokens")
    rates = (400, 100, 1600) if stage == "answer" else (150, 75, 600)
    amount = ((usage["prompt_tokens"] - usage["cached_tokens"]) * rates[0]
              + usage["cached_tokens"] * rates[1] + usage["completion_tokens"] * rates[2])
    require(usage["cost_nano_usd"] == amount <= usage["upper_nano_usd"], "usage price mismatch")


def verify(root, data=None):
    summary = json.loads((root / "summary.json").read_bytes(), object_pairs_hook=unique)
    tracks = summary["benchmarks"]
    require(set(tracks) == set(INPUTS), "both complete suites required")
    total_upper = 0
    for track, meta in tracks.items():
        raw = (root / f"{track}.jsonl").read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == meta["records_sha256"], "ledger checksum mismatch")
        require(meta["dataset_sha256"] == INPUTS[track][1], "dataset binding mismatch")
        rows = [json.loads(x, object_pairs_hook=unique) for x in raw.splitlines()]
        result = aggregate(rows, track)
        require(result == meta["scores"], f"{track}: aggregates mismatch")
        if data:
            pairs = [(x["question_id"], x["category"]) for x in rows]
            require(expected(dataset(data, track), track) == pairs, f"{track}: order, ID or class mismatch")
        hits, total = result["overall"]
        print(track)
        for category, (h, n) in result["categories"].items():
            print(f"  {category} {h}/{n} ({100*h/n:.2f}%)")
        print(f"  Overall {hits}/{total} ({100*hits/total:.2f}%)")
        require(meta["final_failed"] == meta["final_skipped"] == meta["final_timeouts"] == 0,
                "incomplete questions")
        for stage in MODELS:
            usage = meta["usage"][stage]
            check_usage(stage, usage, total)
            total_upper += usage["upper_nano_usd"]
        reader = meta["usage"]["answer"]
        tokens = sum(t["prompt_tokens"] + t["completion_tokens"] for t in meta["usage"].values())
        cost = sum(t["cost_nano_usd"] for t in meta["usage"].values()) / 1e9
        print(f"  Reader and judge combined {tokens:,} tokens, USD {cost:.9f}")
        if hits:
            print(f"  Per correct answer {tokens/hits:,.2f} tokens, USD {cost/hits:.6f}")
        if reader["completed_calls"] == total:
            print(f"  Context Tokens {reader['prompt_tokens']:,}/{total:,} = "
                  f"{reader['prompt_tokens']/total:,.2f}")
        else:
            print("  Context Tokens omitted due to replayed answer calls")
    require(total_upper == summary["upper_nano_usd"] <= 20_000_000_000,
            "combined upper estimate mismatch or cap exceeded")
    if not data:
        print("Pass --data-dir data to compare IDs and categories against the datasets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="OmniMemEval data directory")
    verify(ROOT, parser.parse_args().data_dir)
