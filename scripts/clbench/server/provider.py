"""Read only the requested model credential in memory. Do not follow redirects."""

import json
import os
import time
from contextvars import ContextVar
from pathlib import Path
from threading import BoundedSemaphore

import httpx

REQUEST = ContextVar("request", default={})
BASE = os.environ["PM_CHAT_BASE"].rstrip("/")
CHAT = os.environ["PM_CHAT_MODEL"]
EMBED = os.environ["MOS_EMBEDDER_MODEL"]
DIM = int(os.environ["PROJECT_MEMORY_EMBEDDER_DIMENSION"])
EMBED_BASE = os.environ["MOS_EMBEDDER_API_BASE"].rstrip("/")
assert EMBED == "bge-m3" and DIM == 1024
_embedding_client = httpx.Client(
    trust_env=False,
    follow_redirects=False,
    limits=httpx.Limits(max_connections=48, max_keepalive_connections=24),
)


def credential(embedding):
    if embedding:
        return os.environ["MOS_EMBEDDER_API_KEY"]
    return os.environ["PM_CHAT_KEY"]


_slots = BoundedSemaphore(128)


def post(payload, embedding=False, empty_retry=0):
    with _slots:
        attempts = (
            12
            if embedding and REQUEST.get().get("route") == "/product/search"
            else 5
            if embedding
            else 4
        )
        for ix in range(attempts):
            start = time.monotonic()
            try:
                r = _post(payload, embedding)
                choice = (r.get("choices") or [{}])[0]
                body = choice.get("message", {}).get("content")
                empty = not embedding and (
                    not isinstance(body, str) or not body.strip()
                )
                with Path("/srv/.memos-local/provider-usage.jsonl").open("a") as fp:
                    print(
                        json.dumps(
                            dict(
                                t=time.time(),
                                emb=embedding,
                                seconds=round(time.monotonic() - start, 2),
                                usage=r.get("usage", {}),
                                attempt=ix,
                                empty_retry=empty_retry,
                                empty=empty,
                                finish=choice.get("finish_reason"),
                                model=payload["model"],
                                response_model=r.get("model"),
                                **REQUEST.get(),
                            )
                        ),
                        file=fp,
                    )
                print(
                    "cl_provider",
                    json.dumps(
                        dict(
                            t=time.time(),
                            emb=embedding,
                            seconds=round(time.monotonic() - start, 2),
                            usage=r.get("usage", {}),
                            attempt=ix,
                        )
                    ),
                    flush=True,
                )
                return r
            except RuntimeError as e:
                print("cl_error", type(e).__name__, str(e)[:85], flush=True)
                if ix + 1 == attempts or not any(
                    k in str(e)
                    for k in ("unavailable", "429", "502", "503", "504", "500")
                ):
                    raise
                time.sleep(min(4, 1.6**ix))


_pool = httpx.HTTPTransport(
    trust_env=False,
    limits=httpx.Limits(
        max_connections=128, max_keepalive_connections=128, keepalive_expiry=45
    ),
)
_client = httpx.Client(transport=_pool, follow_redirects=False, trust_env=False)


def _post(payload, embedding=False):
    route = "/embeddings" if embedding else "/chat/completions"
    # TLS verification and SNI always use the model provider's hostname.
    single = embedding and len(payload.get("input", [])) == 1
    deadline = time.monotonic() + 360
    attempt = -1
    while True:
        attempt += 1
        timeout = httpx.Timeout(30 if embedding else 150, connect=12, pool=90)
        try:
            client = _embedding_client if embedding else _client
            endpoint = EMBED_BASE if embedding else BASE
            response = client.post(
                endpoint + route,
                timeout=timeout,
                json=payload,
                headers={"Authorization": "Bearer " + credential(embedding)},
            )
            if single and response.status_code in (502, 503, 504) and attempt == 0:
                continue
            if not response.is_success:
                raise RuntimeError(f"Model API {route} HTTP {response.status_code}")
            result = response.json()
            if result.get("error"):
                raise RuntimeError("Model API request failed")
            return result
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            # Only connection establishment failed. The request has not been transmitted.
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Model API unavailable: " + type(error).__name__
                ) from None
            time.sleep(min(15, 2 + attempt))
        except httpx.TransportError as error:
            if single and attempt == 0:
                continue
            raise RuntimeError(
                "Model API unavailable: " + type(error).__name__
            ) from None


def chat(messages, limit=4096):
    payload = {
        "model": CHAT,
        "messages": messages,
        "temperature": 0,
        "max_tokens": limit,
        "thinking": {"type": "disabled"},
        "stream": False,
    }
    for attempt in range(3):
        response = post(payload, empty_retry=attempt)
        choice = (response.get("choices") or [{}])[0]
        text = choice.get("message", {}).get("content")
        if isinstance(text, str) and text.strip():
            return text.strip(), response.get("usage")
        if choice.get("finish_reason") == "content_filter" or attempt == 2:
            raise RuntimeError(
                "Empty chat completion (%s)" % choice.get("finish_reason")
            )
        time.sleep(1.5**attempt)


def embed(texts):
    import math

    vectors = []
    usage = {"prompt_tokens": 0, "total_tokens": 0}
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        result = post(
            {"model": EMBED, "input": batch, "encoding_format": "float"}, True
        )
        rows = sorted(result["data"], key=lambda r: r["index"])
        if result.get("model") != EMBED or len(rows) != len(batch):
            raise RuntimeError("unexpected BGE model or batch size")
        for i, row in enumerate(rows):
            v = row["embedding"]
            if (
                row["index"] != i
                or len(v) != DIM
                or not all(math.isfinite(t) for t in v)
                or not any(v)
            ):
                raise RuntimeError("invalid BGE embedding")
            vectors.append(v)
        for key in usage:
            usage[key] += result["usage"][key]
    return vectors, usage
