"""Export inline frozen turns for readers that do not use data.load().

Use a fresh destination outside the checkout. This is a data interchange
format. The canonical distribution stores each background exercise once.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data  # noqa: E402


def export(src, out):
    if out.exists():
        raise FileExistsError("Select a fresh output directory")
    if out.resolve().is_relative_to(src.resolve()):
        raise ValueError("Output must be outside the source dataset")
    out.mkdir(parents=True)
    for f in ("instances.json","protocol_digest.json"):
        shutil.copyfile(src/f, out/f)
    for cls in data.CLASSES:
        (out/cls).mkdir()
        for name in ("timelines.json","tasks.jsonl"):
            shutil.copyfile(src/cls/name, out/cls/name)
        rows = data.load_class(str(src),cls)["sessions"]
        with (out/cls/"sessions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows.values():
                for slot in row["slots"]:
                    if "background_id" in slot:
                        slot["source_exercise"] = slot.pop("background_id")
                print(json.dumps(row,ensure_ascii=False),file=stream)
        # Keep the class metadata in sync with the inlined records.
        path = out/cls/"timelines.json"
        timelines = json.loads(path.read_bytes())
        for timeline in timelines:
            for meta in timeline["slots"].values():
                if "background_id" in meta:
                    meta["source_exercise"]=meta.pop("background_id")
        path.write_text(json.dumps(timelines,ensure_ascii=False),encoding="utf-8")
    problems=data.check(data.load(str(out)))
    if problems:
        raise ValueError(problems[:3])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    export(args.data,args.out)
