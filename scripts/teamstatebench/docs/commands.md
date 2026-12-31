# Command reference

Run `tsb` from the repository root after [installation](../README.md#installation).

[Run](#run) · [Score](#score) · [Inspect data](#info) · [Test retrieval](#dryrun) · [Paper presets](#paper)

## run

The default covers all 36 timelines with one worker. Runs go to `outputs/<method>`
or `outputs/<category>/<method>` when `--category` is set. Choose a fresh `--output`
directory to repeat a run or select different timelines. Use `--plan` to inspect the selection and model
without reading credentials, importing the adapter or downloading workspaces.

```bash
tsb run --memory bm25 --category team_update --output outputs/update --plan
tsb run --memory bm25 --category team_update --output outputs/update --workers 2
tsb score outputs/update/bm25
```

| Option | Behavior |
|---|---|
| `--memory` | A key listed by `tsb paper plan` or a trusted Python adapter path. |
| `--task-model`, `--model` | Set the streaming Responses model for the task agent. Defaults to the preset, or DeepSeek-V4.1-Flash-1017 for a plugin. |
| `--memory-model` | Choose the Chat Completions model used by the memory adapter. Defaults to `deepseek-v4.1-flash-1017`. |
| `--embedding-model` | Choose the vector encoder. Defaults to `text-embedding-3-small`. The supplied vector stores expect 1,536 dimensions. |
| `--timelines` | Comma-separated short IDs. The runner includes all scoring views for each ID. |
| `--category` | Select timelines by criterion type and report that category only. Intersects with `--timelines`. |
| `--workers` | Maximum concurrent task containers. Memory updates within each timeline stay in order. |
| `--output`, `--work` | Override the output parent directory. The runner appends only the preset key or adapter filename stem. |
| `--name` | Choose another directory name for a custom adapter. |
| `--resume`, `--retry-incomplete` | Repeat the same command with this flag after stopping the old run. Retain complete timelines and restart unfinished ones with fresh memory. |
| `--plan` | Print the selected configuration, workers, task counts and output location without starting a run. |
| `--gateway` | Use an existing gateway and the active Python environment. Prepare workspaces and services manually. |

Categories follow the four check types. For example, `team_update` requires
24 full timelines with 120 tasks. The score covers the 114 tasks with update
criteria. The six other tasks still contribute to the session history.
Use `team_handoff`, `team_recall` or `personal_interference` for the other categories.

The automatic launcher uses a local Docker bridge on Linux x86-64.
It binds an authenticated proxy to the bridge for the duration of the run.
Use a dedicated machine and trusted adapters. Read the [service requirements](reproduction.md#memory-services)
before running Hindsight or EverOS. For a custom adapter, install its dependencies
in the active Python environment. The launcher accepts literal `NAME=value` settings
from `.env` in the checkout. Exported variables take priority.

### Model routes

| Role | API | Credential pair |
|---|---|---|
| Task | `/v1/responses` | `OPENAI_BASE_URL`, `OPENAI_API_KEY` |
| Memory | `/v1/chat/completions` | `MEMORY_BASE_URL`, `MEMORY_API_KEY` |
| Embedding | `/v1/embeddings` | `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY` |

Set both values for each separate route. Base URLs end in `/v1`. The launcher
accepts HTTPS or a local HTTP endpoint. The existing `UPSTREAM_CHAT_*` and
`UPSTREAM_EMBEDDING_*` pairs work when their new counterparts are empty.
Each omitted pair falls back to the task provider. The managed gateway
passes an ephemeral token to its clients and restricts each endpoint to
the selected model. The local launcher keeps the provider credentials.

Use provider model IDs and check the [API requirements](../README.md#supported-memory-systems).
For example, BM25 issues no model requests for memory, so it takes only the
task model. For `text-embedding-3-large` the gateway requests 1,536 dimensions
to match the reference indexes. Other encoders must return a compatible width.
The paper memory model keeps its original disabled-thinking setting. Replacing
it requires a provider that supports the chosen adapter's request format.

The runner shows completed tasks, finished timelines, execution errors and an
estimated time remaining for this attempt. A failed benchmark check is a
valid score. An execution error can leave a timeline incomplete. The runner
refuses to combine different model IDs, adapter files, code revisions,
categories or selections across attempts. You may change `--workers` on resume.

### Prepare the selected workspaces

The default launcher handles setup. For manual runs, use the [workspace commands](reproduction.md#workspaces)
and [gateway setup](reproduction.md#model-gateway).

| Workspace | What to prepare | Timeout |
|---|---|---:|
| Repository copies | `setup_repos.sh` builds the base image and prepares click and jinja (about 3 GB) | 25 min |
| Office | Base image and bundled `environments/work/<id>/` folders | 25 min |
| Git snapshots | Base image for tool extraction, then `setup_snapshots.py` for `environments/bin/codex`, `environments/bin/rg`, images and snapshots | 30 min |
| Database | Base image, both extracted tools, bundled `environments/dbq` and `products.db` | 15 min |

- The default base tag is `teamstatebench:1`. Set `TSB_IMAGE` before setup and
  evaluation to override it.
- The 67 judged snapshot tasks use 54 distinct instances across 24 images.
  Use `python environments/setup_snapshots.py --timelines django-04` for one timeline,
  or `python environments/setup_snapshots.py --timelines DB-01` to extract the tools
  for the database without preparing snapshots.
- `bash environments/setup_db.sh` downloads `products.db` to `environments/db/`. Override the
  download base with `TSB_DB_URL` or use `TSB_DB_PATH` for an existing copy.

## score

`tsb run --memory` verifies the selected timelines and scores them automatically.
Use `tsb score outputs/<method>` to regenerate the same report from the saved
receipts. Keep the same checkout. A custom adapter file is identified by its
SHA-256 on each attempt. The scorer rejects incomplete trajectories. For
the fixed multi-method table use `tsb paper score` with the original presets.

- `scores.csv` contains `category,tasks,sr,ps`. Rates are fractions. The terminal
  rounds for display. A category run reports only that category.
- `summary.json` also contains selected IDs, model roles, the code and run
  fingerprints, elapsed seconds and token usage by role and attempt. It does
  not contain prompts, responses or credentials.

Scoring uses one complete trajectory per timeline. Resource totals cover the
executed work, including discarded attempts and tasks retained for history.
Time covers adapter initialization, replay and task execution, excluding
environment preparation and downtime between attempts. A forced interruption
may leave an attempt without a recorded duration.

Task usage comes from Codex turns. Memory and embedding usage comes from
responses seen by the managed gateway. Calls outside this gateway, including
external services used directly by a plugin, are outside the counts.
`cached_input_tokens` is a subset of `input_tokens`. The total adds input and
output once. `missing_usage` counts calls with incomplete counters, and
`known_tokens` retains the reported portion. A missing total is `null`.
Custom gateways do not supply memory usage to the launcher.

Use the [original revision](reproduction.md#interruptions-and-integrity) to score
an earlier run. For archived directories with per-task `result.json` files and no
attempt manifests, `tsb score PATH --alone` reads the available deliveries.
Only this older format supports `--name`, `--model`, `--diagnostics` and `--out`.
Keep all run artifacts local.

## info

Print timelines, frozen sessions, judged tasks, points and frozen message characters
per class, followed by distinct totals. Both `info` and `dryrun` accept a comma-separated
`--classes` list. Use full keys for ambiguous IDs in `show` and `messages`.

```bash
tsb info
tsb info --classes team_update
```

## show

Inspect the slot order, members, dates, entries, versions and expected points.

```bash
tsb show team_update/click-11
```

## messages

Inspect the batches passed to `write` for a frozen slot. The default display
previews up to 400 characters per message. `--full` shows the full message **after**
protocol truncation.

```bash
tsb messages team_update/click-11 T2 --full
```

## check

Run the offline integrity checks without Docker.

```bash
tsb check
```

This verifies dataset structure and per-class counts, frozen writes against
`data/protocol_digest.json`, built-in verifier cases, metric aggregation
on synthetic points and a BM25 write/query round trip.
Run the code cases directly with `python -m teamstatebench.checkers.entries`.
With pytest installed, run `python -m pytest tests` or `make test`.

## dryrun

Replay frozen writes and retrieve at every judged slot without launching containers.
Inspect timing, query counts and injected characters. Use `--out` for JSON Lines
with `timeline`, `slot` and `inject`. By default the command prints a summary and
writes no retrieval file. It generates no agent sessions, write-backs or scores.
External plugins may still use paid services, write persistent memory or require
separate token metering.

```bash
tsb dryrun --memory bm25
tsb dryrun --memory examples/my_memory.py --classes team_update --timelines team_update/click-11
tsb dryrun --memory examples/my_memory.py --out inject.jsonl
```

Choose a [built-in control](baselines.md#built-in-controls) or a trusted Python
adapter file. Use short IDs or full keys with `--timelines`. To print the session
order and replay BM25 on one timeline, run `make demo TIMELINE=team_recall/WR-16`.

## paper

Use the [study configuration guide](reproduction.md) for the main table.
These commands use the fixed main-table settings. Use `tsb run --memory` to
experiment with a custom plugin or model.

```bash
tsb paper plan
tsb paper check-env
tsb paper run bm25 --timelines WH-02 --work work/demo-paper
tsb paper score --config bm25 --timelines WH-02 --work work/demo-paper
```

`plan` needs only the checkout. `check-env` checks external inputs.
`paper run` incurs model charges. Use the method’s own Python environment.
`paper score` verifies the same selection and chooses complete trajectories
across attempts. It accepts short timeline IDs only, preserving every view
of a shared task.
