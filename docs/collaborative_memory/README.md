# Collaborative Memory Evaluation

[中文版](./README_zh.md) · [Documentation index](../README.md)

## Overview

This track evaluates how an agent uses information from earlier work.
Choose a benchmark by what changes between tasks.

| Benchmark | Evaluation target | Main metrics |
|---|---|---|
| [TeamStateBench](../../scripts/teamstatebench/README.md) | Continue another teammate's work, recall or update team conventions and keep personal exceptions local | Success rate (SR), task progress score (PS) |
| [CL-Bench](../../scripts/clbench/README.md) | Reuse prior SQL experience as the database schema changes in Database Exploration | Reward, accuracy, token usage |

Run each command block from the OmniMemEval root in Bash. The benchmarks
have separate Python environments and configuration files. For a preview
without model calls, follow [Quick start](#quick-start) after installing
the dependencies below.

## Environment and configuration

### TeamStateBench

Use Python 3.12 and `uv`. Live runs require a dedicated Linux x86-64
host with Docker, Git, curl and a checkout path without spaces.

```bash
uv sync --directory scripts/teamstatebench --python 3.12 --frozen
cp -n scripts/teamstatebench/.env.example scripts/teamstatebench/.env
```

For live runs, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` in
`scripts/teamstatebench/.env`. The task agent needs streaming Responses.
Use a base URL ending in `/v1`. The optional `MEMORY_*` and `EMBEDDING_*`
pairs route Chat Completions and Embeddings separately. Omitted pairs
use the task provider. See [model routes](../../scripts/teamstatebench/docs/commands.md#model-routes)
and the [adapter requirements](../../scripts/teamstatebench/README.md#supported-memory-systems).

### CL-Bench

Use Python 3.13 or 3.14 with `venv`. Replace `python3.13` with `python3.14`
throughout if needed. The following installs the one dependency required
to preview the CL-Bench workload. For live runs, the
[bootstrap script](../../scripts/clbench/bootstrap.sh) installs the
remaining packages during data preparation.

```bash
python3.13 -m venv scripts/clbench/.venv
scripts/clbench/.venv/bin/python -m pip install python-dotenv==1.2.1
cp -n scripts/clbench/.env.example scripts/clbench/.env
```

The full comparison needs Linux x86-64, Docker Engine, Compose v2 and
a local filesystem supporting Unix sockets. Fill in `scripts/clbench/.env`
using the [configuration template](../../scripts/clbench/.env.example)
before running models. Use base URLs ending in `/v1`.

| Settings | Role |
|---|---|
| `DS_BASE`, `DS_KEY` and `LUNA_BASE`, `LUNA_KEY` | Answer models. ICLSystem uses Chat Completions, Codex uses streaming Responses and Claude Code uses Messages. GPT-6-Luna also needs streaming Responses for native file tools. |
| `PM_CHAT_BASE`, `PM_CHAT_KEY` | MemOS memory generation via Chat Completions. Empty fields use the DeepSeek configuration. |
| `MOS_EMBEDDER_API_BASE`, `MOS_EMBEDDER_API_KEY` | MemOS embeddings via `bge-m3` (1,024 dimensions). The service must return the model ID and usage. |

The host calls the answer models. The MemOS container needs access to
the memory and embedding endpoints. Keep both benchmarks' credentials
in their local `.env` files.

## Data preparation

The preview commands use only bundled files. Prepare these resources for
live evaluations.

- **TeamStateBench** includes the [timelines and frozen sessions](../../scripts/teamstatebench/data/README.md).
  The launcher prepares the selected workspaces, including repository
  copies, Git snapshots and `products.db` as needed. See
  [workspace setup](../../scripts/teamstatebench/docs/commands.md#prepare-the-selected-workspaces).
- **CL-Bench** includes the questions. The following command downloads
  `products.db` and `products_drifted.db` from the
  [Database Exploration dataset](https://huggingface.co/datasets/continual-learning-bench/database-exploration),
  checks their digests, installs Codex 0.154.0 and Claude Code 2.1.333
  and runs a local self-test. Omit `--with-cli` for ICLSystem alone.

```bash
PYTHON=python3.13 bash scripts/clbench/bootstrap.sh --with-cli
```

## Quick start

These commands require neither Docker nor API keys. They make no paid
requests.

```bash
scripts/teamstatebench/.venv/bin/tsb paper plan
scripts/teamstatebench/.venv/bin/tsb run --memory mem0 --timelines WH-02 --plan
scripts/clbench/.venv/bin/python scripts/clbench/bench.py plan
```

The TeamStateBench commands list 15 paper presets and preview one office
timeline with 5 tasks and 13 checks. CL-Bench lists the 70 planned runs
across two models and seven harness and memory combinations.

### Check one task per method

The [launcher](../../scripts/run_collaborative_eval.sh) uses each benchmark's
`.venv` or the interpreter specified by `PYTHON`. Use `plan` and `run` for
the regular protocol. Use `smoke --plan` to see exactly which single-task
checks would run. **Removing `--plan` spends model quota.** A single task
can involve multiple model requests.

```bash
./scripts/run_collaborative_eval.sh teamstatebench smoke --memory bm25 grep --parallel 2 --task-model qwen3.8-flash --plan
./scripts/run_collaborative_eval.sh clbench smoke --models ds --harnesses icl codex --arms none --workers 2 --plan
```

- **TeamStateBench** runs WR-09/T1 after M1–M6, skipping 13 intervening
  sessions. The two controls skip writes. Each preset gets its own
  `outputs/sample-*/<preset>/sample.json` under `scripts/teamstatebench/`.
  Check the printed model roles. `--task-model` only changes the agent.
  Set `--memory-model` and `--embedding-model` separately where applicable.
- **CL-Bench** runs the first question of run 0 for each valid combination
  in a fresh `scripts/clbench/runs/sample-*/` batch. See `sample.json` for scores, `state.json`
  for ICLSystem and `actions.jsonl` for the CLIs. The bundled profiles
  support `ds` and `luna`. Start MemOS with `bench.py up` before using
  `--arms full`. The first question starts with empty memory.

For Qwen with MemOS, follow the [single-task checks](./samples.md).
Keep all single-task outputs separate from the benchmark results.

## Advanced runs

**These runs use model quota.** Complete the configuration and data
preparation for the selected benchmark first.

### TeamStateBench

Run the Mem0 preset on all 36 timelines. The launcher prepares a separate
environment for the adapter. The preset uses Chat Completions and
1,536-dimensional embeddings in addition to the task model.

```bash
(
  cd scripts/teamstatebench &&
  source .venv/bin/activate &&
  tsb run --memory mem0 --workers 4 --output outputs
)
```

Use `--timelines WH-02` to restrict the selection or `--category team_update`
to score only update checks. Choose a new output directory for a different
selection. To recover an interrupted run, repeat its command with
`--resume`. Completed timelines stay intact and unfinished ones restart
with fresh memory. See the [full paper protocol](../../scripts/teamstatebench/docs/reproduction.md).

### CL-Bench

The full comparison starts the local MemOS stack and schedules 2,800
answers across two models and seven conditions. All three harnesses run
with no memory and with MemOS. Claude Code also runs with native memory.
The final argument limits concurrent runs. Questions within each run
execute in order.

```bash
bash scripts/clbench/run_all.sh matrix-k5 4
```

For an interrupted batch, retain `scripts/clbench/runs/`,
`scripts/clbench/state/` and the PostgreSQL volume. Keep the checkout
at the same path. Stop the old scheduler before resuming.
The following commands restart the service and finish the remaining work.

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py up
scripts/clbench/.venv/bin/python scripts/clbench/bench.py resume --batch matrix-k5 --workers 4
```

For a paid check of one task per benchmark, see the [MemOS single-task checks](./samples.md).

## Scoring and local outputs

- **TeamStateBench** computes [success rate and progress](../../scripts/teamstatebench/docs/evaluation.md#metrics)
  over scheduled tasks. A task succeeds when it passes every applicable
  check. Progress is the fraction of applicable checks passed, averaged
  across tasks. A task with no applicable checks contributes zero to both.
- **CL-Bench** awards a correct answer 15 points minus the number of SQL
  queries used. An incorrect answer earns zero. Divide the total points for
  a 40-question round by 600 to obtain its Reward. The [report](../../scripts/clbench/METHOD.md)
  averages Reward across the selected models and rounds.

| Benchmark | Output directory for the examples | What to inspect |
|---|---|---|
| TeamStateBench | `scripts/teamstatebench/outputs/mem0/` | `scores.csv` lists task counts, SR and PS. `summary.json` records the selection, model roles and usage. |
| CL-Bench | `scripts/clbench/runs/matrix-k5/report/` | `summary.md` and `CLBench.xlsx` summarize the batch. Check `rounds.csv` and `questions.csv` for individual results. |

CL-Bench generates a local report once all
scheduled runs pass verification. Check progress from the repository root.

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py status --batch matrix-k5
```

After all work finishes, stop the local stack and retain the database volume.

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py down
```

## Extensions and contribution

- Start a TeamStateBench adapter from the [example](../../scripts/teamstatebench/examples/my_memory.py).
  Keep timelines isolated and finish indexing before `write` returns.
  Pass the adapter path to `--memory`.
- For CL-Bench changes, preserve the [question order](../../scripts/clbench/reference/order.json)
  and document any changes to cross-question feedback, retrieval or scoring.
  Use the [validation notes](../../scripts/clbench/VALIDATION.md) to check reports.

Follow the [result submission requirements](../../CONTRIBUTING.md#submitting-benchmark-results)
and [third-party notices](../../THIRD_PARTY_NOTICES.md). Keep raw traces,
memory files and credentials out of version control.
