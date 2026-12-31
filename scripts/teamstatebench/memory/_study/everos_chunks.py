"""EverOS 1.8.0, adapted only for the 8192-token upstream embedding limit.
The SDK, model, event contents, scoring and retrieval parameters stay unchanged.
"""

from pathlib import Path as P
import hashlib, math, sys, os, time, json, threading
import tiktoken
from everos import __version__
from everos.component.embedding.openai_provider import OpenAIEmbeddingProvider

assert __version__ == "1.8.0"
enc = tiktoken.get_encoding("cl100k_base")
original = OpenAIEmbeddingProvider._embed_chunk
audit = P(os.environ["TSB_MEM_DIR"]) / "embedding-recovery.jsonl"
lock = threading.Lock()


def record(action, **data):
    if sys.argv[1:] == ["--check"]:
        return
    audit.parent.mkdir(exist_ok=True, parents=True)
    with lock, audit.open("a") as f:
        print(json.dumps(dict(action=action, time=time.time(), **data)), file=f)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def partition(text):
    pending = text
    while True:
        ts = enc.encode_ordinary(pending)
        if len(ts) <= 8192:
            yield pending, len(ts)
            return
        hi = 8000
        while hi:
            try:
                start = enc.decode(ts[:hi], errors="strict")
                break
            except UnicodeDecodeError:
                hi -= 1
        assert hi and start and pending.startswith(start)
        count = len(enc.encode_ordinary(start))
        assert 0 < count <= 8192
        yield start, count
        pending = pending[len(start) :]


async def embed(self, chunk, *, semaphore=None):
    lengths = [len(enc.encode_ordinary(t)) if len(t.encode()) > 8192 else 0 for t in chunk]
    if not any(v > 8192 for v in lengths):
        return await original(self, chunk, semaphore=semaphore)
    assert self._model == os.environ["TSB_EMB"] and self.dim == 1536
    parts = [list(partition(t)) if n > 8192 else [(t, n)] for t, n in zip(chunk, lengths)]
    texts = [x for group in parts for x, w in group]
    vectors = []
    for pos in range(0, len(texts), self._batch_size):
        vectors.extend(await original(self, texts[pos : pos + self._batch_size], semaphore=semaphore))
    assert len(vectors) == len(texts) and all(len(v) == self.dim for v in vectors)
    out = []
    pos = 0
    for item, group in zip(chunk, parts):
        vec = vectors[pos : pos + len(group)]
        pos += len(group)
        if len(group) == 1:
            out.append(vec[0])
            continue
        assert "".join(t for t, n in group) == item
        weights = [w for t, w in group]
        pooled = [math.fsum(v * w for v, w in zip(col, weights)) for col in zip(*vec)]
        norm = math.sqrt(math.fsum(i * i for i in pooled))
        assert norm > 0 and math.isfinite(norm)
        record("pooled", sha256=sha(item), tokens=weights, dimensions=self.dim)
        out.append([v / norm for v in pooled])
    return out


if __name__ == "__main__":
    OpenAIEmbeddingProvider._embed_chunk = embed
    from everos.entrypoints.cli.launcher import main

    sys.exit(main())
