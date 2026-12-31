"""Rank history chunks by BM25 and present selected chunks in chronological order."""
import math
import re

from teamstatebench.config import MEMORY
from teamstatebench.systems import MemorySystem, _split


class BM25Memory(MemorySystem):
    """Keyword baseline with no model calls: messages are chunked at 6000 characters, queries return the top 12."""

    volatile = True                     # in-memory: a resumed run rewrites the sessions it had already written

    def __init__(self, topk: int = MEMORY["top_k"], chunk: int = MEMORY["chunk_chars"]):
        self.topk, self.chunk = topk, chunk
        self.store = {}

    def write(self, timeline_id, session_id, date, messages):
        ents = self.store.setdefault(timeline_id, [])
        for m in messages:
            ents += [c for c in _split(m["content"], self.chunk) if c.strip()]

    def query(self, timeline_id, text):
        ents = self.store.get(timeline_id) or []
        top = sorted(_bm25(ents, text)[: self.topk])         # best 12 by score, returned in the order they were written
        return "\n".join(ents[i] for i, _s in top)


def _tok(t):
    return re.findall(r"[a-z0-9_]+", t.lower())


def _bm25(docs, q, k1=1.5, b=0.75):
    D = [_tok(d) for d in docs]
    N = len(D)
    if not N:
        return []
    avg = sum(len(d) for d in D) / N or 1
    df = {}
    for d in D:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    qs = set(_tok(q))
    out = []
    for i, d in enumerate(D):
        tf = {}
        for w in d:
            if w in qs:
                tf[w] = tf.get(w, 0) + 1
        sc = sum(math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg))
                 for w, f in tf.items())
        if sc > 0:
            out.append((i, sc))
    return sorted(out, key=lambda x: -x[1])


def create(**kwargs):
    return BM25Memory(**kwargs)
