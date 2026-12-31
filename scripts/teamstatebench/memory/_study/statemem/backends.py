from __future__ import annotations

import math
import os


class BM25Backend:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self._tokens: list[list[str]] = []

    @staticmethod
    def _tokenize(s: str) -> list[str]:
        return s.lower().split()

    def ingest(self, text: str) -> None:
        if not (text or "").strip():
            return
        self.texts.append(text)
        self._tokens.append(self._tokenize(text))

    def search(self, query: str, k: int = 10) -> list[str]:
        if not self.texts:
            return []
        from rank_bm25 import BM25Okapi
        scores = BM25Okapi(self._tokens).get_scores(self._tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.texts[i] for i in order if scores[i] > 0]


class DenseBackend:
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model
        self.texts: list[str] = []
        self._vecs: list[list[float]] = []
        self._client = None

    def _embed(self, text: str) -> list[float]:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=60.0)
        return self._client.embeddings.create(model=self.model, input=[text]).data[0].embedding

    def ingest(self, text: str) -> None:
        if not (text or "").strip():
            return
        self.texts.append(text)
        self._vecs.append(self._embed(text))

    def search(self, query: str, k: int = 10) -> list[str]:
        if not self._vecs:
            return []
        q = self._embed(query)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0

        def sim(v: list[float]) -> float:
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            return sum(a * b for a, b in zip(q, v)) / (qn * vn)

        order = sorted(range(len(self._vecs)), key=lambda i: sim(self._vecs[i]), reverse=True)[:k]
        return [self.texts[i] for i in order]
