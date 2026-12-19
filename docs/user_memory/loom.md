# ClickHouse Loom Setup and Run Configuration

[ClickHouse Loom](https://github.com/ClickHouse/loom) (Apache-2.0) is the
context plane for coding agents: persistent memory, code intelligence, and
documentation linked on one self-hosted ClickHouse-backed server.

## Integration Summary

- **Adapter key:** `loom` (`scripts/client_factory/loom_client.py`)
- **Transport:** Direct REST calls using `requests` (no extra Python SDK required)
- **Endpoints used:**
  - `POST /v1/namespace.register` (registers each user's isolated namespace as `traffic_class: "bench"`, `kind: "bench"`)
  - `POST /v1/memory.set_from_messages` (ingests session turns with `observation_date` from `chat_time`)
  - `POST /v1/memory.search` (retrieves top-k memories scoped strictly to `namespace_scope: "this"`)
  - `POST /v1/erasure.request` (erases only the target user's namespace on `delete(user_id)`)
- **User isolation:** Each OmniMemEval `user_id` maps deterministically to a dedicated Loom namespace (`<LOOM_NAMESPACE_PREFIX>-<safe_id>`). Deleting one user erases only that user's namespace without touching any other user.

## Prerequisites

1. Start a self-hosted ClickHouse Loom server (see the [ClickHouse Loom quickstart](https://github.com/ClickHouse/loom#readme)).
2. Copy the credential-free template:

```bash
cp env_examples/.env.loom .env.loom
```

3. Set `LOOM_API_KEY`, `LOOM_BASE_URL`, and your OmniMemEval answer/judge model credentials in `.env.loom`.

## Configuration Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `LOOM_API_KEY` | Yes | - | Bearer token for the Loom server |
| `LOOM_BASE_URL` | No | `http://localhost:8000` | Base URL of the Loom server |
| `LOOM_ORG` | No | `default` | Loom organization name |
| `LOOM_NAMESPACE_PREFIX` | No | `omnimemeval` | Prefix for per-user isolated namespaces |
| `LOOM_SEARCH_MODE` | No | server default | Optional search mode override (for example `rrf`) |
| `LOOM_RERANK` | No | server default | Optional reranker override (for example `builtin:openai`) |
| `LOOM_REGISTER_BENCH_NAMESPACE` | No | `true` | Register namespaces with `traffic_class="bench"` before writing |
| `LOOM_QPS` | No | `5` | Client-side QPS cap (`0` disables throttling) |
| `LOOM_TIMEOUT` | No | `120` | HTTP request timeout in seconds |

## Example Commands

Run offline adapter unit tests:

```bash
python -m pytest -q scripts/tests/unit/test_loom_client.py
```

Run LoCoMo evaluation against a running Loom server:

```bash
bash scripts/run_locomo_eval.sh --lib loom
```

Run LongMemEval evaluation against a running Loom server:

```bash
bash scripts/run_lme_eval.sh --lib loom
```
