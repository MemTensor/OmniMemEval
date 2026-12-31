"""Chronological raw chunks, cosine top 12; retain protocol text, no LLM."""

import hashlib, json, os, time, threading, urllib.request, collections
from pathlib import Path
import numpy as np
from _common import emb_model
from teamstatebench.config import MEMORY
from teamstatebench.systems import _split


class Dense:
    volatile = True

    def __init__(self):
        self.docs = collections.defaultdict(list)
        self.vectors = collections.defaultdict(list)
        self.cache = collections.defaultdict(dict)
        self.url = os.environ["TSB_BASE_URL"].rstrip("/") + "/embeddings"
        self.logfile = Path(os.environ["TSB_MEM_DIR"]) / "dense.jsonl"
        self.logfile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def log(self, **row):
        with self.lock, self.logfile.open("a") as f:
            print(json.dumps(row), file=f)

    def embed(self, gid, docs):
        cache = self.cache[gid]
        miss = list(dict.fromkeys(v for v in docs if v not in cache))
        for start in range(0, len(miss), 48):
            part = miss[start : start + 48]
            req = urllib.request.Request(
                self.url,
                data=json.dumps(
                    dict(input=part, model=emb_model(), encoding_format="float")
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ["TSB_API_KEY"],
                },
            )
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=210) as r:
                        d = json.load(r)
                    rows = sorted(d["data"], key=lambda v: v["index"])
                    assert [v["index"] for v in rows] == list(range(len(part)))
                    vec = np.array([v["embedding"] for v in rows], dtype="float32")
                    assert vec.shape == (len(part), MEMORY["embedding_dimensions"]) and np.isfinite(vec).all()
                    norms = np.linalg.norm(vec, axis=1, keepdims=True)
                    assert (norms > 0).all()
                    cache.update(zip(part, vec / norms))
                    self.log(
                        group=gid,
                        action="embedding",
                        count=len(part),
                        model=d.get("model"),
                        usage=d.get("usage"),
                        attempt=attempt + 1,
                    )
                    break
                except Exception as e:
                    self.log(
                        group=gid,
                        action="error",
                        attempt=attempt + 1,
                        cause=type(e).__name__,
                        code=getattr(e, "code", None),
                    )
                    if attempt == 2 or getattr(e, "code", 0) in [401, 402, 403]:
                        raise
                    time.sleep(3 * (attempt + 1))
        return [cache[v] for v in docs]

    def write(self, group_id, session_id, date, messages):
        raw = [v for m in messages for v in _split(m["content"], MEMORY["chunk_chars"]) if v.strip()]
        self.docs[group_id].extend(raw)
        self.log(group=group_id, action="write", session=session_id, count=len(raw))

    def query(self, group_id, text):
        docs = self.docs[group_id]
        if not docs:
            return ""
        v = self.vectors[group_id]
        v.extend(self.embed(group_id, docs[len(v) :]))
        q = self.embed(group_id, [text])[0]
        scores = np.asarray(v) @ q
        ix = sorted(int(i) for i in np.argsort(-scores, kind="stable")[:MEMORY["top_k"]])
        answer = "\n".join(docs[i] for i in ix)
        self.log(
            group=group_id,
            action="query",
            size=len(docs),
            indices=ix,
            cosines=[float(scores[i]) for i in ix],
            sha256=hashlib.sha256(answer.replace(chr(0), "").encode()).hexdigest(),
        )
        return answer


def create():
    return Dense()
