# Shilu Adapter

This adapter connects OmniMemEval's **User Memory** benchmark suite to a local [Shilu](https://github.com/shilu-rs/shilu) (`v0.3.3`) Rust + SQLite binary over its CLI JSON protocol.

## Overview

- **Library key:** `shilu`
- **Supported Shilu version:** `0.3.3` (GNU AGPL-3.0-only, zero write-time LLM calls, zero plain-text vector DB, zero extra Python dependencies)
- **Transport:** Local CLI subprocess (`shilu`)
  - `shilu init` (initializes an isolated store per benchmark `user_id`)
  - `shilu import --jsonl -` (ingests verbatim messages with bitemporal `observed_us`/`occurred_from`/`occurred_to`, deterministic `idempotency_key`, and per-user `logical` tag)
  - `shilu locate --json -` and `shilu open --json -` (retrieves top-k witnesses and reads SHA-256-verified raw original bytes with `derived == false`)
  - `shilu forget --logical <tag> --expected <plan>` followed by directory cleanup on `delete(user_id)`
- **User isolation:** Each OmniMemEval `user_id` maps deterministically and unambiguously to a dedicated local store directory (`<SHILU_STORE_DIR>/<slug>-<sha256_16>/canonical.db` + `trust/`). Deleting one user cryptographically shreds and removes only that user's store directory without affecting other users.

## Prerequisites

1. Install the `shilu` `v0.3.3` binary (see the [Shilu README](https://github.com/shilu-rs/shilu#readme)):

```bash
curl -fsSL https://raw.githubusercontent.com/shilu-rs/shilu/main/scripts/install.sh | sh
```

2. Copy the credential-free template:

```bash
cp env_examples/.env.shilu .env.shilu
```

3. Optionally set `SHILU_BINARY` (if `shilu` is not on `PATH`) and `SHILU_STORE_DIR`, plus the OmniMemEval answer (`ANSWER_MODEL`, `ANSWER_BASE_URL`, `ANSWER_API_KEY`) and judge (`EVAL_MODEL`, `EVAL_BASE_URL`, `EVAL_API_KEY`) fields in `.env.shilu`.

## Configuration Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SHILU_BINARY` | No | `shilu` on `PATH` | Path to the executable `shilu` binary |
| `SHILU_STORE_DIR` | No | `./shilu_stores` | Root directory holding per-user isolated Shilu stores |
| `SHILU_NAMESPACE` | No | `file` | Single witness namespace grant passed via `--allow` |
| `SHILU_TIMEOUT` | No | `120` | Subprocess timeout in seconds |
| `SHILU_MAX_OPEN_LEN` | No | `4096` | Byte window size per `shilu open` call |
| `ANSWER_MODEL` / `ANSWER_BASE_URL` / `ANSWER_API_KEY` | Yes | - | Answer generation LLM settings read by OmniMemEval runners |
| `EVAL_MODEL` / `EVAL_BASE_URL` / `EVAL_API_KEY` | Yes | - | LLM-as-judge scoring settings read by OmniMemEval runners |

## Example Commands

Run offline adapter unit tests:

```bash
python -m pytest -q scripts/tests/unit/test_shilu_client.py
```

Run a bounded LongMemEval smoke check (ingestion + search + cleanup, no answer/judge calls):

```bash
./scripts/run_lme_eval.sh --lib shilu --env .env.shilu --version smoke_shilu \
  --streaming 1 --start-idx 0 --end-idx 0 --to-step 2
```

Run LoCoMo evaluation:

```bash
./scripts/run_locomo_eval.sh --lib shilu --env .env.shilu
```
