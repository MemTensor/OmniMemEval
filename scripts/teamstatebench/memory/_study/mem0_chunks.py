"""Use the study's token-weighted pooling only for oversized Mem0 inputs."""

from pathlib import Path
import os, json, threading, math, hashlib, time
from mem0.embeddings.openai import OpenAIEmbedding
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
lock = threading.Lock()
original = OpenAIEmbedding.embed


def pieces(text):
    # Work at Unicode boundaries and verify the exact token count of each part.
    while text:
        tokens = enc.encode_ordinary(text)
        if len(tokens) <= 8192:
            yield text, len(tokens)
            return
        hi = 8000
        while True:
            try:
                head = enc.decode(tokens[:hi], errors="strict")
                break
            except UnicodeDecodeError:
                hi -= 1
        assert head and text.startswith(head)
        n = len(enc.encode_ordinary(head))
        assert n <= 8192
        yield head, n
        text = text[len(head) :]


def embed(self, text, memory_action=None):
    normal = text.replace("\n", " ")
    if len(normal.encode()) <= 8192 or len(enc.encode_ordinary(normal)) <= 8192:
        return original(self, text, memory_action)
    parts = list(pieces(normal))
    assert "".join(s for s, n in parts) == normal
    vectors = self.embed_batch([s for s, n in parts], memory_action)
    assert len(parts) == len(vectors) and all(len(v) == 1536 for v in vectors)
    weights = [n for s, n in parts]
    v = [math.fsum(a * b for a, b in zip(col, weights)) for col in zip(*vectors)]
    norm = math.sqrt(math.fsum(x * x for x in v))
    assert norm > 0 and math.isfinite(norm)
    store = Path(os.environ["TSB_MEM_DIR"])
    store.mkdir(exist_ok=True, parents=True)
    with lock, (store / "chunks.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    time=time.time(),
                    sha256=hashlib.sha256(normal.encode()).hexdigest(),
                    tokens=weights,
                    action=memory_action,
                    dimensions=len(v),
                )
            ),
            file=f,
        )
    return [x / norm for x in v]


def install():
    OpenAIEmbedding.embed = embed
