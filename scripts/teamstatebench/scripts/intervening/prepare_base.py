"""Select the release timelines from the original, pre-intervention data archive."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


sys.path.insert(0, str(ROOT / "src"))
from teamstatebench.data import workspace  # noqa: E402

SEED = 20261219


def release_ids(base: Path) -> dict[str, list[str]]:
    """Reconstruct the nested, stratified sample using the archived timeline metadata."""
    def read(cls):
        rows = json.loads((base / cls / "groups.json").read_bytes())
        return {row["id"]: row for row in rows}

    def pool(rows, space, *, difficulty=None, repo=None, tasks=None):
        return {key for key, row in rows.items() if workspace(row) == space
                and (difficulty is None or row["difficulty"] == difficulty)
                and (repo is None or row["repo"] == repo)
                and (tasks is None or len(row["tests"]) == tasks)}

    update, recall, handoff = map(read, ("team_update", "team_recall", "team_handoff"))
    if (len(update), len(recall), len(handoff)) != (63, 25, 25):
        raise ValueError("Unexpected archive. Use the data from 6c1a729.")
    copies = pool(update, "repo")
    standard = pool(update, "snapshot", difficulty="standard")
    hard = pool(update, "snapshot", difficulty="hard")
    recall_code = pool(recall, "snapshot")
    handoff_code = pool(handoff, "snapshot")
    # All draws use sorted short IDs. Order is part of the sampling protocol.
    rng = random.Random(SEED)
    pilot = set()
    for ids, n in ((copies, 3), (standard, 2), (hard, 1),
                   (recall_code, 1), (pool(recall, "work"), 2),
                   (handoff_code, 1), (pool(handoff, "work"), 2)):
        pilot.update(rng.sample(sorted(ids), n))

    # The intermediate sample has 25 candidates per family.
    rng = random.Random(SEED)
    shared = set()
    for ids, quota in ((copies, 13), (standard, 8), (hard, 4)):
        shared.update(ids & pilot)
        shared.update(rng.sample(sorted(ids - pilot), quota - len(ids & pilot)))

    def rank(key):
        return hashlib.sha256(f"{SEED}:{key}".encode()).digest()

    def fill(ids, quota):
        keep = ids & pilot
        if not len(keep) <= quota <= len(ids):
            raise ValueError("Invalid sampling stratum")
        return keep.union(sorted(ids - keep, key=rank)[:quota - len(keep)])

    h = fill(handoff_code, 3) | fill(pool(handoff, "work"), 8) | fill(pool(handoff, "db"), 1)
    r = (fill(recall_code, 4) | fill(pool(recall, "work", tasks=4), 2)
         | fill(pool(recall, "work", tasks=6), 6))
    u = (fill(shared & pool(update, "repo", repo="click"), 2)
         | fill(shared & pool(update, "repo", repo="jinja"), 4)
         | fill(shared & standard, 4) | fill(shared & hard, 2))
    if len(pilot) != 12 or not pilot <= h | r | u:
        raise ValueError("Missing original timelines")
    return {"team_handoff": sorted(h), "team_recall": sorted(r),
            "team_update": sorted(u), "personal_interference": sorted(u)}


def project(base: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError("Use a fresh output directory")
    if (base / "intervening").exists():
        raise ValueError("Expected the original data directory at commit 6c1a729")
    manifest = ROOT / "data/timeline_ids.json"
    selection = json.loads(manifest.read_text(encoding="utf-8"))
    if release_ids(base) != selection:
        raise ValueError("The archived sampling frame does not reproduce the manifest")
    short_ids = set().union(*selection.values())
    if (len(short_ids) != 36 or any(len(set(ids)) != 12 for ids in selection.values())
            or selection["team_update"] != selection["personal_interference"]):
        raise ValueError("Invalid release membership")

    out.mkdir(parents=True)
    instances = set()
    for cls, ids in selection.items():
        source, target = base / cls, out / cls
        target.mkdir()
        timelines = [t for t in json.loads((source / "groups.json").read_bytes()) if t["id"] in ids]
        if sorted(t["id"] for t in timelines) != sorted(ids):
            raise ValueError(f"{cls} has missing or duplicated timelines")
        (target / "timelines.json").write_text(json.dumps(timelines, ensure_ascii=False), encoding="utf-8")
        for t in timelines:
            instances.update(t["slots"][k]["instance_id"] for k in t["tests"] if "instance_id" in t["slots"][k])
        for name in ("sessions.jsonl", "tasks.jsonl"):
            with (source / name).open(encoding="utf-8") as source_rows, (target / name).open(
                "w", encoding="utf-8"
            ) as output:
                for line in source_rows:
                    record = json.loads(line)
                    if record["group_id"].split("/")[1] in ids:
                        # Older archives use the pre-rename schema. Only rename the two outer keys.
                        names = {"group_id": "timeline_id", "tasks_in_group": "tasks_in_timeline"}
                        row = {names.get(k, k): v for k, v in record.items()}
                        print(json.dumps(row, ensure_ascii=False), file=output)

    for name, keys in (("instances.json", instances), ("protocol_digest.json", short_ids)):
        full = json.loads((base / name).read_bytes())
        subset = {key: full[key] for key in sorted(keys)}
        (out / name).write_text(json.dumps(subset, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / manifest.name).write_bytes(manifest.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    project(args.base, args.out)
