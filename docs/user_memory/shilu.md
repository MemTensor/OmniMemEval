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
| `SHILU_NAV_TOP_K` / `SHILU_NAV_BATCH_SIZE` / `SHILU_NAV_WORKERS` | No | `32` / `4` / `4` | Coordinate budget and micro-batch settings for the optional sidecar (`64` used in the 6-board run below) |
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
SHILU_NAV_TOP_K=64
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

## Result Provenance

- **Run author & dates:** Shilu maintainers, 2027-01-02 to 2027-01-03 (CST).
- **Versions:** Shilu `v0.5.2` (`shilu-v7@631b1866d4b112ffcb7f17232035a26ef8b0f34d`, release binary `SHA-256: f7d22cb46c694e2dd7d2893eed0d29fd2ab76925be6098adedf8ea1f0d8aa2a0`, `GNU AGPL-3.0-only`); OmniMemEval harness `feat/shilu-self-hosted` (`408cd5bdb4011302183191a880df38f7ea033c30`, `scripts/utils/prompts.py` unmodified).
- **Public verification artifacts:** Per-question responses, judge verdicts, sanitized `OFFICIAL_REPORT.json` files, and standalone `verify_all6.py` recomputation script are published on the [Shilu `v0.5.2` GitHub Release](https://github.com/shilu-rs/shilu/releases/tag/v0.5.2) (`shilu-v0.5.2-omnimemeval-all6-artifacts.tar.gz`).
- **Unified configuration (all 6 tracks, zero per-benchmark switches, zero write-time LLM calls):** `SHILU_READ_MODE=adapter`, `SHILU_TRANSPORT_MODE=serve`, `SHILU_COVERAGE_FIRST=1`, `SHILU_DEEP_READ=1`, `SHILU_READ_WHOLE_IF_FITS=1`, `SHILU_WIDE_BUDGET=1`, `SHILU_MAX_BYTES=131072`, `SHILU_NAV_SIDECAR=1`, `SHILU_NAV_EMBED_MODEL=embeddinggemma-2-Q8_0`, `SHILU_NAV_TOP_K=64` (`derived_bytes_to_reader == 0`). Production defaults stay thin (`16 KiB` primary / `64 KiB` deep read); the full run explicitly enabled the `128 KiB` wide budget.
- **Models & comparability:** Answer generation used `gpt-6.3-astra` (`reasoning_effort=high`, single pass via Codex CLI, unmodified upstream `ANSWER_PROMPT`). Judging used `Gemini Neon (Medium)` with unmodified upstream judge prompts across the 5 LLM-judged tracks (6,107 questions) and official deterministic `extract_choice_answer` on PersonaMem v2 (5,000 questions, independently re-verified with 0 mismatches). Because these models differ from the recommended `gpt-4.1-mini-2025-04-14` / `gpt-4o-mini-2024-07-18` baseline, scores are not directly comparable to `gpt-4.1-mini` rows.
- **Coverage & erasure hygiene:** `11,107 / 11,107` questions completed (`0` failed, `0` skipped, `0` speaker/role conflicts); every user/conversation store passed two-phase cryptographic erasure (`delete` + `shilu verify` `live=0`, `0` leftover store directories).
- **Context Tokens accounting:** Table `Context Tokens` values report exact `tiktoken` (`o200k_base`) counts of the rendered official answer prompt plus Shilu-retrieved context (`190,340,007` tokens / `11,107` calls = `17,137` mean). Codex CLI harness-billed `prompt_tokens` (which include CLI system wrapper overhead) are disclosed alongside each track below (`380,123,562` total, `43.09%` cached, `902,308` output tokens).

| Track | Questions (`ok/total`) | Overall | Rendered Context Tok *(total / calls)* | Codex-Billed Prompt Tok *(cached %)* | Dataset SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| LoCoMo (Cat 1–4) | 1,540 / 1,540 | 93.51 *(1,440/1,540)* | 24,937 *(38,403,361 / 1,540)* | 39,635 *(37.89%)* | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| LongMemEval-S | 500 / 500 | 96.20 *(481/500)* | 14,720 *(7,359,795 / 500)* | 29,250 *(39.98%)* | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| BEAM 100K | 400 / 400 | 77.02 +/- 31.59 | 17,406 *(6,962,462 / 400)* | 68,218 *(66.31%)* | `c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace` |
| BEAM 10M | 200 / 200 | 69.71 +/- 36.23 | 30,492 *(6,098,435 / 200)* | 108,963 *(68.15%)* | `shard0: 31d96fd47ec56221...`, `shard1: a4f13fe25af51d57...` |
| PersonaMem v2 | 5,000 / 5,000 | 69.42 *(3,471/5,000)* | 14,215 *(71,075,048 / 5,000)* | 28,898 *(40.99%)* | `95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52` |
| HaluMem-Medium | 3,467 / 3,467 | 95.76 *(3,320/3,467)* | 17,433 *(60,440,906 / 3,467)* | 31,984 *(38.45%)* | `486fbc130a5c8781a2af27ffa508a1d7855245137aa449c193ac4d29c45634e7` |
