# Shilu Adapter

This adapter connects OmniMemEval's **User Memory** benchmark suite to a local [Shilu](https://github.com/shilu-rs/shilu) (`v0.5.0`) Rust + SQLite memory engine.

## Overview

- **Library key:** `shilu`
- **Supported Shilu version:** `0.5.0` (GNU AGPL-3.0-only, zero write-time LLM calls, zero default plain-text vector DB, bitemporal coordinates, native S7 turn-adjacency links, and per-unit cryptographic erasure)
- **Ingestion:** `shilu import --jsonl -` packs each session into a verbatim `SourceRevision` with S7 turn-adjacency anchors (`session_thread`, `turn_id`, `prev_turn`), normalized `speaker`/`actor` metadata, exact bitemporal `observed_us`/`occurred_from`/`occurred_to` timestamps, deterministic `idempotency_key`, and a shared per-user `logical` tag.
- **Retrieval (`SHILU_READ_MODE=adapter`, default):** Uses `shilu-adapter` (`LocalProtocolClient` over persistent `shilu serve --stdio` + `Adapter.read` + `format_evidence_packet`):
  - **Lossless whole-store reads (`SHILU_READ_WHOLE_IF_FITS=1`)**: delivers all authorized originals verbatim when a user's store fits within **both** `256 KiB` and `4,000` witnesses (upstream `outline_summary` caps).
  - **Coverage-first deep reads (`SHILU_COVERAGE_FIRST=1`, `SHILU_DEEP_READ=1`)**: runs deterministic facet extraction, temporal time-bucket scanning (forwarding LongMemEval's `question_date` as `now_us`), S7 neighbor expansion (`context_ws`), and round-robin source interleaving with implicit budget scaling up to `min(128 KiB, effective_window_tokens * 2)`, SHA-256 verification, and `derived_bytes_to_reader == 0`. Note that `SHILU_DEEP_READ=1` and `SHILU_NAV_SIDECAR=1` operate through the `SHILU_COVERAGE_FIRST=1` path (`SHILU_NAV_SIDECAR=1` fails closed at init if `SHILU_COVERAGE_FIRST=0`). When `SHILU_COVERAGE_FIRST=0`, whole-store reads still apply independently if `SHILU_READ_WHOLE_IF_FITS=1` and the store fits within `256 KiB` and `4,000` witnesses; otherwise, when no explicit `SHILU_MAX_BYTES` is set, `Adapter.read` falls back to its default `16 KiB` primary budget.
  - **Optional pure-coordinate semantic navigation sidecar (`SHILU_NAV_SIDECAR=1`, default OFF)**: mounts Shilu's external `extras/semantic-nav-sidecar` solely through `Adapter(nav_port=...)` returning positive integer witness IDs only, with per-user cache isolation under `<user_dir>/.nav_sidecar`.
  - **Bare CLI fallback (`SHILU_READ_MODE=cli`)**: optional binary-only mode using `shilu locate --json -` and `shilu open --json -` with SHA-256 range/quote verification and no `shilu-adapter` dependency.
- **User isolation & erasure:** Each OmniMemEval `user_id` maps deterministically and unambiguously to a dedicated local store directory (`<SHILU_STORE_DIR>/<slug>-<sha256_16>/canonical.db` + `trust/`). `delete(user_id)` closes any cached stdio reader across live client instances, executes Shilu's two-phase cryptographic erasure (`shilu forget --logical <tag> --expected <plan>`), records a receipt verified against `shilu verify` (`live=0`) for safe retry if directory removal is interrupted, removes `.nav_sidecar/`, and removes the directory only after confirmed erasure.

## Prerequisites

1. Build and install the pinned `Shilu 0.5.0` release tag from source (avoid unpinned floating installers so the exact binary and `shilu-adapter` version remain reproducible; note that public `v0.5.0` tag publication on `github.com/shilu-rs/shilu` is required before non-local reproduction):

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/shilu-rs/shilu.git
cd shilu
cargo build --release --locked -p shilu
python -m pip install ./packages/shilu-adapter
# Optional: point SHILU_BINARY to ./target/release/shilu (or install onto PATH)
```

2. Copy the credential-free template:

```bash
cp env_examples/.env.shilu .env.shilu
```

3. Set `SHILU_BINARY` (if `shilu` is not on `PATH`) and `SHILU_STORE_DIR`, plus the OmniMemEval answer (`ANSWER_MODEL`, `ANSWER_BASE_URL`, `ANSWER_API_KEY`) and judge (`EVAL_MODEL`, `EVAL_BASE_URL`, `EVAL_API_KEY`) fields in `.env.shilu`.

## Configuration Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SHILU_BINARY` | No | `shilu` on `PATH` | Path to the executable `shilu` binary |
| `SHILU_STORE_DIR` | No | `./shilu_stores` | Root directory holding per-user isolated Shilu stores |
| `SHILU_NAMESPACE` | No | `file` | Single witness namespace grant passed via `--allow` |
| `SHILU_TIMEOUT` | No | `120` | Subprocess / stdio MCP timeout in seconds |
| `SHILU_READ_MODE` | No | `adapter` | `adapter` (full Shilu 0.5.0 unified read via `shilu-adapter`) or `cli` (bare `locate` + `open`) |
| `SHILU_TRANSPORT_MODE` | No | `serve` | `serve` (persistent stdio MCP) or `cli` for `shilu_adapter.LocalProtocolClient` |
| `SHILU_COVERAGE_FIRST` | No | `1` | Enable deterministic multi-channel coverage-first retrieval (`0` or `1`); required for `SHILU_DEEP_READ` and `SHILU_NAV_SIDECAR` |
| `SHILU_READ_WHOLE_IF_FITS` | No | `1` | Enable lossless whole-store reads when authorized originals fit within `256 KiB` and `4,000` witnesses (`0` or `1`) |
| `SHILU_DEEP_READ` | No | `1` | Enable implicit deep-read packing budget up to `min(128 KiB, effective_window_tokens * 2)` when a store exceeds the whole-read cap (`0` or `1`, requires `SHILU_COVERAGE_FIRST=1`) |
| `SHILU_MAX_BYTES` | No | *(unset)* | Optional explicit UTF-8 byte cap (`1..65536`) in `adapter` mode (not applied in bare `cli` mode); leave unset for default budgets |
| `SHILU_MAX_OPEN_LEN` | No | `4096` | Byte window size per `shilu open` call in `cli` mode |
| `SHILU_NAV_SIDECAR` | No | `0` | Opt-in (`1`) to mount Shilu's external pure-coordinate semantic nav sidecar (`nav_port`, requires `SHILU_READ_MODE=adapter` and `SHILU_COVERAGE_FIRST=1`) |
| `SHILU_NAV_EMBED_URL` | If sidecar=1 | - | Local OpenAI-compatible `/v1/embeddings` base URL |
| `SHILU_NAV_EMBED_MODEL` | If sidecar=1 | - | Embedding model identifier bound to sidecar cache epochs |
| `SHILU_NAV_SIDECAR_PATH` | No | - | Optional path to `extras/semantic-nav-sidecar` if not on `PYTHONPATH` |
| `SHILU_NAV_TOP_K` / `SHILU_NAV_BATCH_SIZE` / `SHILU_NAV_WORKERS` | No | `32` / `4` / `4` | Coordinate budget and micro-batch settings for the optional sidecar |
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

## Bounded Real-Backend Smoke Check

Verified locally against the `Shilu 0.5.0` release binary (`shilu 0.5.0`, `shilu-adapter 0.5.0`, `SHILU_READ_MODE=adapter`, `SHILU_TRANSPORT_MODE=serve`, `SHILU_COVERAGE_FIRST=1`, `SHILU_READ_WHOLE_IF_FITS=1`, `SHILU_DEEP_READ=1`, `SHILU_NAV_SIDECAR=0`, no answer/judge LLM calls):

- **Bounded streaming run:** Synthetic 40-conversation `run_lme_eval.sh --lib shilu --streaming 1 --to-step 2` under `ulimit -n 64` completed `40/40` with zero file-descriptor leaks and zero surviving `shilu serve` child processes.
- **Two-user isolation & erasure:** Verified dated and undated ingestion, lossless whole-read (`exhausted=true`), non-duplicated LoCoMo single-copy context, S7 `context_ws` neighbor expansion, `question_date` temporal windowing, strict `SHILU_MAX_BYTES` ceiling enforcement, fail-closed `delete()` preservation on all four failure cases, and idempotent retry cleanup after confirmed `shilu forget`.
