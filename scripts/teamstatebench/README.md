<div align="center">

# TeamStateBench

**Evaluating Cross-User Memory in Collaborative AI Agents**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/) [![CI](https://github.com/wanghai673/TeamStateBench/actions/workflows/ci.yml/badge.svg)](https://github.com/wanghai673/TeamStateBench/actions/workflows/ci.yml) [![MIT license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Overview](#benchmark-overview) · [Dataset](data/) · [Quick Start](#quick-start) · [Custom&nbsp;memory](#evaluate-your-memory-system) · [Paper&nbsp;configurations](docs/reproduction.md#python-environments)

</div>

**TeamStateBench** tests whether an agent can continue a teammate’s work, follow shared conventions as they change and keep personal exceptions local. The [dataset](docs/dataset.md) contains **36 timelines, 205 tasks and 621 executable checks** across software development, office administration and database exploration.

[![The four task categories illustrated with prior sessions, a teammate’s request and the expected outcome.](assets/task-classes.png)](assets/task-classes.png)

## Benchmark Overview

Each [timeline](docs/dataset.md#composition) follows a team’s work on one project in chronological order. Together, the timelines span **1,162 scheduled sessions**. In **151 cross-user tasks**, the requester did not participate in the sessions that established the relevant facts or conventions.

| Task category | What the agent must do | Timelines | Tasks | Checks |
|---|---|---:|---:|---:|
| [Team Handoff](docs/dataset.md#team-handoff) | Continue work started by a teammate | 12 | 85 | 173 |
| [Team Recall](docs/dataset.md#team-recall) | Follow conventions that remain in effect | 12 | 60 | 120 |
| [Team Update](docs/dataset.md#team-update) | Apply the latest revision to a convention | 24 | 114 | 180 |
| [Personal Interference](docs/dataset.md#personal-interference) | Limit exceptions to the intended person or task | 12 | 60 | 148 |
| **Total** | | **36** | **205** | **621** |

Each [executable check](docs/evaluation.md#metrics) belongs to one category. A task can involve several categories, so the total counts each task and timeline once.

## Installation

Use [uv](https://docs.astral.sh/uv/) for Python 3.12. Live evaluations also require a dedicated Linux x86-64 host with Docker, Git, Bash and curl. Choose a checkout path without spaces.

```bash
git clone https://github.com/wanghai673/TeamStateBench.git
cd TeamStateBench
uv sync
source .venv/bin/activate
cp -n .env.example .env
```

Set the task provider in `.env`. Use a base URL ending in `/v1` that supports streaming Responses. For a single provider, fill in only the first pair.

```dotenv
# Task agent
OPENAI_BASE_URL=
OPENAI_API_KEY=

# Optional memory LLM
MEMORY_BASE_URL=
MEMORY_API_KEY=

# Optional embedding model
EMBEDDING_BASE_URL=
EMBEDDING_API_KEY=
```

Each optional route takes its own URL and key. Memory models use Chat Completions and vector encoders use Embeddings. Keep credentials in the local `.env` file.

## Quick Start

### Run an evaluation

Preview the models, workload and output path. This command runs without Docker or API credentials.

```bash
tsb run --memory mem0 --plan
```

Run the preset with `tsb run --memory mem0`. The expanded command lets you change each model independently.

```bash
tsb run \
  --memory mem0 \
  --task-model deepseek-v4.1-flash-1017 \
  --memory-model deepseek-v4.1-flash-1017 \
  --embedding-model text-embedding-3-small \
  --workers 4 \
  --output outputs/
```

The first run prepares the selected workspaces, installs adapter dependencies and starts a temporary gateway. Live runs use your API quota. The runner verifies completed timelines, prints SR and PS, and saves `summary.json` and `scores.csv` under `outputs/mem0/`.

### Configuration

| Option | Purpose | Default |
|---|---|---|
| `--memory` | Choose a preset below or a Python adapter | Required |
| `--task-model` | Execute tasks in the workspace | Preset |
| `--memory-model` | Process and retrieve memories | `deepseek-v4.1-flash-1017` |
| `--embedding-model` | Encode text for vector retrieval | `text-embedding-3-small` |
| `--category` | Score one task category | All four |
| `--timelines` | Select comma-separated [timeline IDs](data/timeline_ids.json) | All 36 |
| `--workers` | Run independent timelines in parallel | `1` |
| `--output` | Set the parent directory for this run | `outputs/` |
| `--resume` | Retry unfinished timelines with fresh memory | Off |
| `--plan` | Inspect the run without executing tasks | Off |

### Supported memory systems

Use the key next to each method with `--memory`. Every method needs a task model. The last column lists the additional model services it uses.

| Family | Method and CLI key | Memory APIs |
|---|---|---|
| Long context | [DeepSeek](memory/long_context/adapter.py) `ds120` · [Qwen](memory/long_context/adapter.py) `qw120` · [GPT](memory/long_context/adapter.py) `gpt120` | None |
| External memory | [GrepMem](memory/grepmem/adapter.py) `grep` | None |
| | [Letta MemFS](memory/letta/fresh.py) `letta` · [StateMem](memory/statemem/adapter.py) `state` | Chat |
| | [Mem0](memory/mem0/adapter.py) `mem0` · [Hindsight](memory/hindsight/adapter.py) `hindsight` · [EverOS](memory/everos/adapter.py) `everos` | Chat + embeddings |
| Retrieval | [BM25](memory/bm25/adapter.py) `bm25` | None |
| | [Dense retrieval](memory/dense/adapter.py) `dense` | Embeddings |
| | [MemoRAG](memory/memorag/adapter.py) `memorag` · [GraphRAG](memory/graphrag/adapter.py) `graphrag` | Chat + embeddings |
| Controls | [No Memory](src/teamstatebench/systems.py) `none` · [Oracle](src/teamstatebench/protocol.py) `oracle` | None |

`tsb paper plan` lists all 15 [paper presets](configs/memory/presets.json). The long-context agents use the most recent 120K tokens. The supplied vector indexes use 1,536 dimensions. Hindsight also needs [PostgreSQL with pgvector](docs/reproduction.md#memory-services).

### Select tasks and resume

```bash
# Score one category
tsb run --memory bm25 \
  --category team_handoff

# Run selected timelines separately
tsb run --memory bm25 \
  --timelines WH-02,DB-01 \
  --output runs/subset

# Resume the interrupted run
tsb run --memory bm25 \
  --category team_handoff --resume

# Recheck a saved run
tsb score outputs/team_handoff/bm25
```

Choose `team_handoff`, `team_recall`, `team_update` or `personal_interference`. The runner keeps complete timelines so earlier work remains available. It scores only the selected category and defaults to `outputs/<category>/<method>/`. To resume, keep the same checkout, models, selection and output directory.

## Evaluate Your Memory System

[![A timeline of users interacting with their own agents. Earlier sessions write to one shared memory. The next agent queries it, delivers work for executable checks and writes the session back.](assets/evaluation.png)](assets/evaluation.png)

Start with the runnable [example adapter](examples/my_memory.py). Install any additional dependencies in the active environment.

```bash
cp -n examples/my_memory.py my_memory.py
```

Implement two methods in `MyMemory`. Each timeline has one shared memory across users. Keep different timelines isolated.

```python
class MyMemory:
    def write(self, timeline_id, session_id,
              date, messages):
        ...

    def query(self, timeline_id, text) -> str:
        ...
```

| Argument | What the runner supplies |
|---|---|
| `timeline_id` | Shared namespace for one project timeline |
| `session_id` | Session identifier with a batch suffix for long sessions |
| `date` | Session date in `YYYY-MM-DD` format |
| `messages` | Ordered `role` and `content` records including user requests, replies and tool interactions |
| `text` | First 1,500 characters of the current request |

Finish indexing before `write` returns. Return context from `query`, or `""` for no context. The task agent receives the full request and works in a fresh workspace. The runner writes the resulting interaction back for later tasks.

For model-backed adapters, the optional [`MemoryClient`](docs/baselines.md#model-client) provides `chat(messages)` and `embed(texts)` using the configured memory and embedding routes.

```bash
tsb run \
  --memory my_memory.py \
  --task-model deepseek-v4.1-flash-1017 \
  --workers 4
```

## Evaluation Metrics

[Executable checks](src/teamstatebench/checkers/) assess each submission. For task $i$, let $A_i$ be the applicable checks and $c_{ij}$ equal 1 when check $j$ passes.

**Success Rate (SR)** is the fraction of successful tasks. A task earns $y_i=1$ if at least one check applies and all applicable checks pass. Otherwise $y_i=0$.

$$
\mathrm{SR}=\frac{1}{N}\sum_{i=1}^{N}y_i
$$

**Task Progress Score (PS)** gives partial credit by averaging the fraction of checks passed within each task.

$$
\mathrm{PS}=\frac{1}{N}\sum_{i=1}^{N}\frac{\sum_{j\in A_i} c_{ij}}{\max(1,|A_i|)}
$$

Both scores are zero for a task with no applicable checks. A task can contribute to multiple categories and counts once overall. [Scoring protocol](docs/evaluation.md#metrics)

| Local file | Contents |
|---|---|
| `scores.csv` | Task count, SR and PS for each reported category and the overall run when applicable |
| `summary.json` | Scores, selected timelines, model IDs, execution time and [token usage](docs/commands.md#score) by role |

## Repository Structure

```text
TeamStateBench/
├── assets/              # Benchmark figures
├── configs/
│   ├── agents/          # Task model IDs
│   └── memory/          # Presets and retrieval settings
├── data/                # Timelines, sessions and tasks
├── environments/        # Docker, workspaces and gateway
├── memory/              # Adapters by method
│   ├── bm25/            # Keyword retrieval
│   ├── mem0/            # Fact storage and search
│   └── ...              # Other memory systems
├── src/teamstatebench/
│   ├── checkers/        # Executable checks
│   ├── client.py        # Chat and embedding client
│   ├── launch.py        # Setup and run orchestration
│   ├── runner.py        # Timeline execution
│   ├── protocol.py      # Memory inputs and task prompts
│   ├── metrics.py       # SR and PS
│   └── score.py         # Aggregation across tasks
├── examples/            # Custom adapter template
├── scripts/             # Setup and offline validation
├── tests/               # Protocol and integration tests
├── docs/                # Dataset and evaluation details
├── .env.example         # Provider settings
├── pyproject.toml       # Python package and CLI
├── LICENSE              # MIT license
└── README.md            # Installation and usage
```

## Citation

Cite the [software release](CITATION.cff) and include the Git revision you evaluated.

[MIT license](LICENSE) · [Third-party licenses](memory/NOTICE.md)
