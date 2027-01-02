# Shilu Adapter

This adapter connects OmniMemEval's **User Memory** benchmark suite to a local [Shilu](https://github.com/shilu-rs/shilu) (`v0.5.2`) Rust + SQLite memory engine.

## Overview

- **Library key:** `shilu`
- **Supported Shilu version:** `0.5.2` (GNU AGPL-3.0-only, zero write-time LLM calls, zero default plain-text vector DB, bitemporal coordinates, native S7 turn-adjacency links, and per-unit cryptographic erasure)
- **Ingestion:** `shilu import --jsonl -` packs each session into a verbatim `SourceRevision` with S7 turn-adjacency anchors (`session_thread`, `turn_id`, `prev_turn`), normalized `speaker`/`actor` metadata, exact bitemporal `observed_us`/`occurred_from`/`occurred_to` timestamps, deterministic `idempotency_key`, and a shared per-user `logical` tag.
- **Retrieval (`SHILU_READ_MODE=adapter`, default):** Uses `shilu-adapter` (`LocalProtocolClient` over persistent `shilu serve --stdio` + `Adapter.read` + `format_evidence_packet`):
  - **Lossless whole-store reads (`SHILU_READ_WHOLE_IF_FITS=1`)**: by default, delivers all authorized originals verbatim for stores up to `256 KiB` and `4,000` witnesses. An explicit `SHILU_MAX_BYTES` replaces the byte limit.
  - **Coverage-first deep reads (`SHILU_COVERAGE_FIRST=1`, `SHILU_DEEP_READ=1`)**: runs deterministic facet extraction, complementary user/time-window/standing-rule tracks, S7 neighbor expansion (`context_ws`), and anti-bloat RRF coverage ordering with implicit budget scaling up to `min(64 KiB, effective_window_tokens * 2)`, SHA-256 verification, and `derived_bytes_to_reader == 0`. With `SHILU_COVERAGE_FIRST=0`, eligible whole-store reads still work. Other reads fall back to 16 KiB unless an explicit cap is set.
  - **Optional pure-coordinate semantic navigation sidecar (`SHILU_NAV_SIDECAR=1`, default OFF)**: mounts Shilu's external `extras/semantic-nav-sidecar` solely through `Adapter(nav_port=...)` returning positive integer witness IDs only, with per-user cache isolation under `<user_dir>/.nav_sidecar`.
  - **Bare CLI fallback (`SHILU_READ_MODE=cli`)**: optional binary-only mode using `shilu locate --json -` and `shilu open --json -` with SHA-256 range/quote verification and no `shilu-adapter` dependency.
- **User isolation & erasure:** Each OmniMemEval `user_id` maps deterministically and unambiguously to a dedicated local store directory (`<SHILU_STORE_DIR>/<slug>-<sha256_16>/canonical.db` + `trust/`). `delete(user_id)` closes any cached stdio reader across live client instances, executes Shilu's two-phase cryptographic erasure (`shilu forget --logical <tag> --expected <plan>`), records a receipt verified against `shilu verify` (`live=0`) for safe retry if directory removal is interrupted, removes `.nav_sidecar/`, and removes the directory only after confirmed erasure.

## Prerequisites

1. From the OmniMemEval root, build the binary and install the adapter from the same pinned Shilu checkout. The clone command requires a published `v0.5.2` tag. If you already have the source, skip the clone and substitute your checkout path for `../shilu`.

```bash
git clone --branch v0.5.2 --depth 1 https://github.com/shilu-rs/shilu.git ../shilu
(cd ../shilu && cargo build --release --locked -p shilu)
python -m pip install ../shilu/packages/shilu-adapter
../shilu/target/release/shilu --version
```

2. Copy the credential-free template.

```bash
cp env_examples/.env.shilu .env.shilu
```

3. For the build above, set `SHILU_BINARY=../shilu/target/release/shilu` in `.env.shilu`. Configure `SHILU_STORE_DIR` and the OmniMemEval answer (`ANSWER_MODEL`, `ANSWER_BASE_URL`, `ANSWER_API_KEY`) and judge (`EVAL_MODEL`, `EVAL_BASE_URL`, `EVAL_API_KEY`) fields in `.env.shilu`.

## Configuration Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SHILU_BINARY` | No | `shilu` on `PATH` | Path to the executable `shilu` binary |
| `SHILU_STORE_DIR` | No | `./shilu_stores` | Root directory holding per-user isolated Shilu stores |
| `SHILU_NAMESPACE` | No | `file` | Single witness namespace grant passed via `--allow` |
| `SHILU_TIMEOUT` | No | `120` | Subprocess / stdio MCP timeout in seconds |
| `SHILU_READ_MODE` | No | `adapter` | `adapter` (full Shilu 0.5.2 unified read via `shilu-adapter`) or `cli` (bare `locate` + `open`) |
| `SHILU_TRANSPORT_MODE` | No | `serve` | `serve` (persistent stdio MCP) or `cli` for `shilu_adapter.LocalProtocolClient` |
| `SHILU_COVERAGE_FIRST` | No | `1` | Enable deterministic multi-channel coverage-first retrieval (`0` or `1`); required for `SHILU_DEEP_READ`, `SHILU_WIDE_BUDGET` and `SHILU_NAV_SIDECAR` |
| `SHILU_READ_WHOLE_IF_FITS` | No | `1` | Enable whole-store reads for up to `4,000` witnesses within the byte limit (default `256 KiB`) |
| `SHILU_DEEP_READ` | No | `1` | Enable implicit deep-read packing budget up to `min(64 KiB, effective_window_tokens * 2)` when a store exceeds the whole-read cap (`0` or `1`, requires `SHILU_COVERAGE_FIRST=1`) |
| `SHILU_MAX_BYTES` | No | *(unset)* | Explicit UTF-8 byte cap for `adapter` reads. Accepts `1..65536` by default or `1..262144` with wide budgets. Leave unset for automatic budgets. |
| `SHILU_WIDE_BUDGET` | No | `0` | Set to `1` to allow larger explicit caps. Requires `SHILU_READ_MODE=adapter` and `SHILU_COVERAGE_FIRST=1`. |
| `SHILU_MAX_OPEN_LEN` | No | `4096` | Byte window size per `shilu open` call in `cli` mode |
| `SHILU_NAV_SIDECAR` | No | `0` | Opt-in (`1`) to mount Shilu's external pure-coordinate semantic nav sidecar (`nav_port`, requires `SHILU_READ_MODE=adapter` and `SHILU_COVERAGE_FIRST=1`) |
| `SHILU_NAV_EMBED_URL` | If sidecar=1 | - | Local server base URL, e.g. `http://127.0.0.1:19351`. The sidecar appends `/v1/embeddings`. |
| `SHILU_NAV_EMBED_MODEL` | If sidecar=1 | - | Embedding model identifier bound to sidecar cache epochs |
| `SHILU_NAV_SIDECAR_PATH` | No | - | Optional path to `extras/semantic-nav-sidecar` if not on `PYTHONPATH` |
| `SHILU_NAV_TOP_K` / `SHILU_NAV_BATCH_SIZE` / `SHILU_NAV_WORKERS` | No | `32` / `4` / `4` | Coordinate budget and micro-batch settings for the optional sidecar |
| `ANSWER_MODEL` / `ANSWER_BASE_URL` / `ANSWER_API_KEY` | Yes | - | Answer generation LLM settings read by OmniMemEval runners |
| `EVAL_MODEL` / `EVAL_BASE_URL` / `EVAL_API_KEY` | Yes | - | LLM-as-judge scoring settings read by OmniMemEval runners |

### Read budgets for large-volume Tier A runs

With the default `SHILU_WIDE_BUDGET=0`, explicit caps must be in `1..65536`. Setting `SHILU_WIDE_BUDGET=1` allows `1..262144`. For a 128 KiB budget, set these two entries in `.env.shilu`.

```dotenv
SHILU_WIDE_BUDGET=1
SHILU_MAX_BYTES=131072
```

- Leaving `SHILU_MAX_BYTES` blank preserves the automatic budgets even with wide budgets enabled. The primary budget is 16 KiB, deep reads use up to 64 KiB, and eligible whole-store reads use up to 256 KiB. Bare `cli` reads ignore this cap.
- An explicit cap also limits whole-store reads. On partial reads, when the source outline reports a positive `total_bytes`, the packing budget is `min(SHILU_MAX_BYTES, max(64 KiB, total_bytes // 8))`. For example, a 768 KiB store gets up to 96 KiB with the settings above. The formatted packet remains bounded by `SHILU_MAX_BYTES`.
- Wide budgets and the sidecar are independent options. Enabling either requires both `SHILU_READ_MODE=adapter` and `SHILU_COVERAGE_FIRST=1`. The client rejects incompatible settings at initialization.

### Optional local embeddinggemma sidecar

The sidecar is off by default (`SHILU_NAV_SIDECAR=0`). With `llama-server` installed and a local copy of `embeddinggemma-2-Q8_0.gguf`, install the sidecar dependencies and start the server in a separate terminal. Substitute your model path below.

```bash
python -m pip install -r ../shilu/extras/semantic-nav-sidecar/requirements.txt
llama-server -m /path/to/embeddinggemma-2-Q8_0.gguf --embedding --pooling mean \
  --host 127.0.0.1 --port 19351 -c 32768 -np 4 -b 8192 -ub 8192
```

Set these entries in `.env.shilu`. Point `SHILU_NAV_SIDECAR_PATH` at the directory containing `semantic_nav.py`, or leave it blank if that directory is on `PYTHONPATH`.

```dotenv
SHILU_NAV_SIDECAR=1
SHILU_NAV_EMBED_URL=http://127.0.0.1:19351
SHILU_NAV_EMBED_MODEL=embeddinggemma-2-Q8_0
SHILU_NAV_SIDECAR_PATH=../shilu/extras/semantic-nav-sidecar
SHILU_NAV_TOP_K=32
SHILU_NAV_BATCH_SIZE=4
SHILU_NAV_WORKERS=4
```

The sidecar sends queries and text excerpts to the local `/v1/embeddings` endpoint and returns only witness IDs to the adapter. Whole-store reads bypass navigation. To exercise the sidecar on a small sample, set `SHILU_READ_WHOLE_IF_FITS=0` for the smoke check below, then restore it to `1`.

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

Verified locally with `shilu 0.5.2` and `shilu-adapter 0.5.2`, without answer or judge calls.

- **Default budgets, sidecar disabled.** Under `ulimit -n 64`, `run_lme_eval.sh --lib shilu --streaming 1 --to-step 2` returned the expected context for 40/40 synthetic conversations. No user directories or test `shilu serve` processes remained.
- **128 KiB wide budget, local sidecar enabled.** With whole-store reads disabled, two synthetic users each retrieved their own preference without the other user's data. Deletion removed both user directories and their sidecar caches.
