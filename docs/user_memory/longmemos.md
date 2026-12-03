# LongMemOS

LongMemOS exposes a REST memory service built on the UAMP v0.2 contract (`/v2/memories/ingest`, `/v2/memories/recall`, `/v2/memories/verify`, and `/v2/memories/scopes/reset`).

The `longmemos` adapter is implemented purely with the Python standard library (`http.client` with thread-local HTTP/HTTPS Keep-Alive connection reuse and disconnect recovery) and requires no additional third-party SDK dependencies.

## Setup

From the OmniMemEval repository root, use Python 3.11 or newer:

```bash
cp env_examples/.env.longmemos .env.longmemos
```

Fill in `.env.longmemos` (never commit the filled file):

| Variable | Meaning |
| --- | --- |
| `LONGMEMOS_BASE_URL` | Gateway base URL, for example `https://eval.longmemos.com`. Required. |
| `LONGMEMOS_API_KEY` | Bearer evaluation API key. Required. |
| `LONGMEMOS_TOP_K` | Default recall limit (`>= 1`, default `20`). |
| `LONGMEMOS_TIMEOUT_SEC` | Per-request socket timeout in seconds (default `60`). |
| `LONGMEMOS_MAX_RETRIES` | Retry budget for `429`, `408`, `5xx`, and socket resets (default `4`). |
| `LONGMEMOS_SCOPE_PREFIX` | Root UAMP scope prefix (default `org:omnimemeval`). |
| `LONGMEMOS_CONSISTENCY` | Write consistency header (`strong` or `eventual`, default `strong`). |

Configure `ANSWER_*` and `EVAL_*` credentials locally before running full benchmarks. The adapter smoke check below calls neither LLM endpoint.

## Service contract and adapter behavior

All requests send a Bearer token using `LONGMEMOS_API_KEY` with `Content-Type: application/json` and HTTP Keep-Alive connection reuse.

| Method | Route | Purpose |
| --- | --- | --- |
| `add()` | `POST /v2/memories/ingest` | Ingest message turns with speaker labels, RFC3339 `effective_at`, session metadata, and per-message `Idempotency-Key`. |
| `search()` / `recall_raw()` | `POST /v2/memories/recall` | Recall excerpts scoped strictly to `user_scope(user_id)`. |
| `verify()` | `POST /v2/memories/verify` | Verify recalled UTF-8 byte spans and SHA-256 digests. |
| `delete()` | `POST /v2/memories/scopes/reset` | Reset all records under `user_scope(user_id)` across restarts without affecting other users. |

Behavior notes:

- **Scope isolation**: `user_scope(user_id)` uses a single uniform versioned encoding `<LONGMEMOS_SCOPE_PREFIX>/user:u1_<slug>_<sha256>` (<= 256 ASCII chars) over the raw UTF-8 `user_id` bytes (preserving whitespace and case) and raises on collision, so distinct `user_id`s never map to the same scope.
- **Speaker, session, and timestamp preservation**: Speaker names are formatted as `Name: text` without double-prefixing. Explicit `session_id` inputs are validated raw on the adapter (rejecting blank strings, control characters, and inputs > 4096 UTF-8 bytes without silent trimming or omission) and forwarded unmodified alongside `turn_index` and UTC RFC3339 `effective_at` (normalized from `chat_time` ISO, LoCoMo dates, or Unix epochs). The gateway serves as the single encoding authority for session grouping (`<= 128` UTF-8 bytes literal vs `> 128` UTF-8 bytes domain-separated SHA-256), and recalled excerpts preserve `[effective_at] excerpt` on `search()`.
- **LoCoMo mapping**: Like other shared-store adapters, LoCoMo sessions keep photo descriptions (`blip_caption` appended as `[image: ...]`) and are ingested once under `speaker_a_user_id` with `session_key`, then searched via `shared_conv_search`.
- **Error handling and fail-closed acknowledgements**: Non-retryable `4xx` errors (`400`, `401`, `403`, `404`, `409`, `413`, `422`) raise `LongMemOSError` immediately with zero retries and zero credential exposure. HTTP `2xx` responses must carry valid JSON objects and route confirmation fields (`event_id`, `write_scope`, strict 64-hex `payload_sha256`/byte length, and RFC3339 `committed_at` on ingest; full item schema including strict RFC3339 `effective_at`, exact UTF-8 byte-span width matching `excerpt`, string enum typing, and digest validation on recall; strict 64-hex `recomputed_sha256` matching both local `raw_span_text` SHA-256 and `expected_sha256` on `verify`; or `reset=true` with matching `scope` and positive `epoch_gen`); empty or malformed `2xx` bodies fail closed rather than reporting success. `429` (honoring `Retry-After`), `5xx`, `TimeoutError`, and stale socket resets retry up to `LONGMEMOS_MAX_RETRIES`.

## Verified integration smoke

Checked against a containerized LongMemOS UAMP v0.2 service (`v0.2.2-eval`, `LONGMEMOS_TOP_K=50`, `LONGMEMOS_CONSISTENCY=strong`):

- Multi-user `add()` / `search(..., top_k=50)` returned 50 in-scope records with zero cross-user leakage (`top_k=51` rejected with HTTP `400`).
- `verify()` confirmed SHA-256 and UTF-8 byte spans across stored events.
- Calling `delete(user_id)` via `delete_user_data("longmemos", client, user_id)` followed by gateway container restart yielded `0` recalled items for the reset user (and `404` on pre-reset `verify()`), while another user sharing the same key retained 100% of records and verifications intact.

## Adapter smoke and unit tests

Run the offline unit test suite using bare Python stdlib or `pytest`:

```bash
python -m unittest discover -s scripts/tests/unit -p "test_longmemos_client.py" -v
```

Against a running LongMemOS gateway:

```bash
python - <<'PY'
from scripts.client_factory.registry import create_client

with create_client("longmemos") as client:
    client.add([{"role": "user", "content": "My favorite drink is green tea."}], "smoke-user-a")
    hits = client.search("favorite drink", "smoke-user-a", 20)
    assert any("green tea" in h for h in hits)
    client.delete("smoke-user-a")
print("add=1 search=1 delete=1")
PY
```
