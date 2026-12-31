"""An index build and local search with one isolated, current-prefix-only workspace."""

from pathlib import Path as P
import os, sys, json, hashlib, asyncio, time, subprocess, importlib.metadata
import pandas as pd
import graphrag.api as api
from graphrag.config.load_config import load_config

assert importlib.metadata.version("graphrag") == "3.3.0"
w = P(sys.argv[1])
key = sys.argv[2]
req = json.loads((w / (key + ".request.json")).read_text())


def sha(b):
    return hashlib.sha256(b).hexdigest()


assert {p.stem: sha(p.read_bytes()) for p in (w / "input").glob("*.txt")} == req["history"]
assert sha(json.dumps([req["history"], req["query"]], sort_keys=True).encode()) == key
cfg = load_config(w)
print("start", key, time.time(), len(req["history"]))
output = w / "output"


async def work():
    # Recompute over the visible prefix, caching extraction by unchanged text units.
    if not (w / (key + ".index_complete")).exists():
        result = await api.build_index(config=cfg, method="standard", verbose=False)
        for step in result:
            print("step", getattr(step, "workflow", "-"), type(getattr(step, "error", None)).__name__)
            if getattr(step, "error", None):
                raise step.error
        assert result
        (w / (key + ".index_complete")).touch()

    def read(name):
        return pd.read_parquet(output / (name + ".parquet"))

    docs = read("documents")
    assert len(docs) == len(req["history"]), (len(docs), len(req["history"]))
    frames = {
        n: read(n)
        for n in ["entities", "communities", "community_reports", "relationships", "text_units"]
    }
    sizes = {k: len(v) for k, v in frames.items()}
    print("indexed", sizes, time.time())
    assert all(sizes.values())
    response, context = await api.local_search(
        config=cfg,
        **frames,
        covariates=None,
        community_level=2,
        response_type="Multiple Paragraphs",
        query=req["query"],
    )
    assert isinstance(context, dict)
    tables = {
        k: json.loads(v.to_json(orient="records", force_ascii=False))
        for k, v in context.items()
        if isinstance(v, pd.DataFrame)
    }
    parts = []
    for label in ("reports", "entities", "relationships", "sources"):
        rows = tables.get(label, [])
        if not rows:
            continue
        parts.append("## " + label)
        for row in rows:
            t = (
                row.get("text")
                or row.get("content")
                or " | ".join(
                    str(row[f])
                    for f in ("entity", "source", "target", "title", "description")
                    if row.get(f)
                )
            )
            if t:
                parts.append("- " + t)
    assert any(tables.get(k) for k in ("entities", "relationships", "reports")) and len(parts) > 1, [
        (k, len(v)) for k, v in tables.items()
    ]
    answer = "\n".join(parts).replace(chr(0), "")
    files = {k: sha((output / (k + ".parquet")).read_bytes()) for k in frames}
    v = dict(
        key=key, sizes=sizes, index=files, tables=tables, answer=answer, sha256=sha(answer.encode())
    )
    tmp = w / (key + ".response.tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False))
    os.replace(tmp, w / (key + ".response.json"))
    print("finished", key, len(answer), time.time())


asyncio.run(work())
