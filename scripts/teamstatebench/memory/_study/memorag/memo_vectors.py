"""Exact cosine search and per-timeline embedding cache for the MemoryArena API port."""

import hashlib, os, time
import numpy as np


class DenseRetriever:
    def __init__(self, encoder, hits, api_client, **kwargs):
        self.encoder = encoder
        self.k = hits
        self.api = api_client
        self.cache = {}

    def remove_all(self):
        self.v = None

    def vec(self, texts):
        def sha(t):
            return hashlib.sha256(t.encode()).digest()

        needed = list(dict.fromkeys(t for t in texts if sha(t) not in self.cache))
        for i in range(0, len(needed), 32):
            part = needed[i : i + 32]
            r = self.api.embeddings.create(input=part, model=self.encoder, encoding_format="float")
            data = sorted(r.data, key=lambda a: a.index)
            assert [e.index for e in data] == list(range(len(part)))
            v = np.asarray([e.embedding for e in data], dtype="float32")
            assert v.shape == (len(part), 1536) and np.isfinite(v).all()
            n = np.linalg.norm(v, axis=1, keepdims=True)
            assert (n > 0).all()
            self.cache.update(zip(map(sha, part), v / n))
        return np.stack([self.cache[sha(t)] for t in texts])

    def add(self, docs):
        self.v = self.vec(docs)

    def search(self, queries, **kw):
        scores = self.vec(queries) @ self.v.T
        I = np.argsort(-scores, axis=1, kind="stable")[:, : self.k]
        self.I = I
        self.queries = list(queries)
        return np.take_along_axis(scores, I, 1), I
