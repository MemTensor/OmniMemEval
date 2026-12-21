# ClickHouse Loom Adapter

This adapter connects OmniMemEval's **User Memory** benchmark suite to a self-hosted [ClickHouse Loom](https://github.com/ClickHouse/loom) server over its HTTP API.

## Overview

- **Library key:** `loom`
- **Supported Loom version:** `1.4.2` (verified against `ClickHouse/loom` `main` commit `c2dd2f74b`)
- **Transport:** REST (`POST /v1/*`) via `BaseApiClient`
  - `POST /v1/namespace.register` (optional `traffic_class: "bench"`, `kind: "bench"` bookkeeping)
  - `POST /v1/memory.set_from_messages` (ingests conversation batches with `org`, `namespace`, `agent`, `user_id`, `session_id`, `messages`, and `observation_date`)
  - `POST /v1/memory.search` (retrieves top-k memories scoped strictly to `namespace_scope: "this"` and extracts `content_excerpt`)
  - `POST /v1/erasure.request` and `POST /v1/erasure.status` (erases only the target user's namespace on `delete(user_id)` and verifies saga completion)
- **User isolation:** Each OmniMemEval `user_id` maps deterministically and unambiguously to a dedicated Loom namespace (`<LOOM_NAMESPACE_PREFIX>-<slug>-<sha256_16>`). Always appending a 16-hex-character SHA-256 digest of the raw `user_id` prevents collisions between mixed-case, punctuated, or pre-hashed IDs so deleting one user never touches another user's namespace.

## Prerequisites

1. Start a self-hosted ClickHouse Loom `1.4.2` server (see the [ClickHouse Loom quickstart](https://github.com/ClickHouse/loom#readme)).
2. Copy the credential-free template:

```bash
cp env_examples/.env.loom .env.loom
```

3. Set `LOOM_API_KEY`, `LOOM_BASE_URL`, and both the OmniMemEval answer (`ANSWER_MODEL`, `ANSWER_BASE_URL`, `ANSWER_API_KEY`) and judge (`EVAL_MODEL`, `EVAL_BASE_URL`, `EVAL_API_KEY`) fields in `.env.loom`.

## Configuration Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `LOOM_API_KEY` | Yes | - | Bearer token for the Loom server |
| `LOOM_BASE_URL` | No | `http://localhost:8000` | Base URL of the Loom server |
| `LOOM_ORG` | No | `default` | Loom organization name |
| `LOOM_AGENT` | No | `omnimemeval` | Agent identifier sent on `memory.set_from_messages` |
| `LOOM_NAMESPACE_PREFIX` | No | `omnimemeval` | Prefix for per-user isolated namespaces |
| `LOOM_SEARCH_MODE` | No | server default | Optional search mode override (for example `rrf`) |
| `LOOM_RERANK` | No | server default | Optional reranker override (for example `builtin:openai`) |
| `LOOM_REGISTER_BENCH_NAMESPACE` | No | `true` | Register namespaces with `traffic_class="bench"` before writing |
| `LOOM_ERASURE_POLL_TIMEOUT` | No | `30` | Seconds to poll `erasure.status` if `erasure.request` returns `in_progress` (`0` disables polling) |
| `LOOM_ERASURE_POLL_INTERVAL` | No | `1` | Interval in seconds between `erasure.status` polls |
| `LOOM_QPS` | No | `5` | Client-side QPS cap (`0` disables throttling) |
| `LOOM_TIMEOUT` | No | `120` | HTTP request timeout in seconds |
| `ANSWER_MODEL` / `ANSWER_BASE_URL` / `ANSWER_API_KEY` | Yes | - | Answer generation LLM settings read by OmniMemEval runners |
| `EVAL_MODEL` / `EVAL_BASE_URL` / `EVAL_API_KEY` | Yes | - | LLM-as-judge scoring settings read by OmniMemEval runners |

## Example Commands

Run offline adapter unit tests:

```bash
python -m pytest -q scripts/tests/unit/test_loom_client.py
```

Run LoCoMo evaluation against a running Loom server:

```bash
bash scripts/run_locomo_eval.sh --lib loom --env .env.loom
```

Run LongMemEval evaluation against a running Loom server:

```bash
bash scripts/run_lme_eval.sh --lib loom --env .env.loom
```
