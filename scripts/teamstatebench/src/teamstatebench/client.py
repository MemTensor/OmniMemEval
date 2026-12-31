"""Optional, dependency-free access to the model routes of a running adapter."""
from __future__ import annotations

import json
import os
from urllib.request import Request, urlopen

from .study_io import require


class MemoryClient:
    """Use the memory and embedding models selected by tsb run."""

    def __init__(self):
        if not all(os.getenv(k) for k in ("TSB_BASE_URL", "TSB_API_KEY", "TSB_LLM", "TSB_EMB")):
            raise RuntimeError("Instantiate MemoryClient in an adapter launched by tsb run --memory.")
        self._url = os.environ["TSB_BASE_URL"].rstrip("/")
        self._token = os.environ["TSB_API_KEY"]
        self.memory_model = os.environ["TSB_LLM"]
        self.embedding_model = os.environ["TSB_EMB"]

    def _post(self, endpoint, **body):
        req = Request(self._url + endpoint, data=json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json"})
        with urlopen(req, timeout=600) as response:
            return json.load(response)

    def chat(self, messages: list[dict], **options) -> str:
        """Return a text completion for a list of role/content messages."""
        require(not options.get("stream") and "model" not in options,
                "Use non-streaming chat and select the model with --memory-model.")
        result = self._post("/chat/completions", model=self.memory_model, messages=messages, **options)
        text = result["choices"][0]["message"]["content"]
        require(isinstance(text, str), "Expected a text completion from the memory model.")
        return text

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding per input, in input order."""
        require(isinstance(texts, list) and all(isinstance(t, str) for t in texts),
                "Pass a list of strings to embed().")
        if not texts:
            return []
        result = self._post("/embeddings", model=self.embedding_model, input=texts, encoding_format="float")
        rows = sorted(result["data"], key=lambda row: row["index"])
        require([row["index"] for row in rows] == list(range(len(texts))), "Incomplete embedding batch.")
        return [row["embedding"] for row in rows]
