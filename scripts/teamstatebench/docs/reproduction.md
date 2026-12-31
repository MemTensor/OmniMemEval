# Reproducing the main table

The [paper runner](../src/teamstatebench/paper.py) uses the 36 released
timelines for every method. It runs each task once, verifies the trajectory
and scores all applicable views of that delivery. The checkout includes the
adapter code, input data and checks. It contains no saved model answers,
indexes or scores.

For a single method, `tsb run --memory <key>` uses the same execution and
scoring protocol with [automatic setup](../README.md#quick-start). Omit
model overrides to use the paper settings. The paper scorer checks the task,
memory and embedding model IDs before it accepts a run. To reproduce all
rows, follow the manual setup and batch commands below.

## Offline checks

From the repository root, use Python 3.10 or newer. Installation downloads
the test dependencies. Once installed, the commands below run locally.

```bash
python -m pip install -e '.[dev]'
make verify
tsb paper plan
```

The plan lists the adapter, environment and task model for each row. `make verify` checks the pack, runs regression tests and replays all frozen
sessions through the built-in deterministic controls. Model-backed retrieval
and new task execution require the live environments below.

## Live prerequisites

Use a dedicated Linux x86-64 host with Python 3.12, Git, Bash, GNU tools,
curl and Docker with `host-gateway` support. Run from a clean checkout in a
path without spaces. The Codex task agent runs unattended in a disposable
container, with a writable task directory. Use an isolated network and
dedicated credentials with spend limits. Keep other private files and
services off that network.

### Workspaces

```bash
bash environments/setup_repos.sh
python3.12 environments/setup_snapshots.py
bash environments/setup_db.sh
```

The first step builds the [base image](../environments/image/Dockerfile) with
Codex CLI 0.154.0 and checks out Click and Jinja. The second extracts
`codex` and `rg` and prepares the 54 Git snapshots and their Docker images
from [the instance manifest](../data/instances.json). The last downloads
`products.db` from CL-bench. The 16 office workspaces are included under
[environments/work](../environments/work). The database service permits 15 queries per task.
The handoff requires a correct answer within six.

`tsb paper check-env` checks the prepared repositories, Git trees, tools
and database against [the initial input digests](../environments/paper_inputs.json).
It uses the same checks as the live runner. Image tags can change upstream.
To investigate a mismatch, check the setup log and revision before rebuilding
the affected workspace. See [workspace preparation](commands.md#prepare-the-selected-workspaces)
for subset and download options.

### Python environments

[Task models](../configs/agents/models.json) map short names to provider model IDs.
[Memory presets](../configs/memory/presets.json) assign one task model, adapter and
environment to each paper method. [Shared settings](../configs/memory/settings.json)
specify the memory model, embedding and retrieval parameters. The launcher, gateway
and scorer read these files. A changed configuration requires a new run directory.
Use the original checkout to verify runs started on earlier revisions.

```bash
bash scripts/setup_paper.sh --all
work/venvs/base/bin/tsb paper check-env
```

The [installer](../scripts/setup_paper.sh) creates separate virtual
environments under `work/venvs/` to preserve incompatible SDK versions.
It also primes the tokenizer cache. To install only a subset, pass the
environment names, for example `bash scripts/setup_paper.sh base rag`.
Use the same user and tokenizer cache for setup and execution. The
[requirements](../environments/requirements) select the packages from the
study environment. The Letta entry pins the bundled CLI wheel by hash.

| Key | Configuration | Environment | Memory supplied to the task agent |
|---|---|---|---|
| `qw120` | Qwen3.8-Flash | base | [Latest 120,000 history tokens](../memory/long_context/adapter.py) |
| `gpt120` | GPT-6-Luna | base | Same buffer |
| `ds120` | DeepSeek-V4.1-Flash | base | Same buffer |
| `mem0` | [Mem0](../memory/mem0/adapter.py) | mem0 | Up to 12 facts from a local Qdrant store |
| `letta` | [Letta MemFS](../memory/letta/fresh.py) | letta | Markdown memory, 20,000 characters per file, up to 12 read-only model calls |
| `hindsight` | [Hindsight](../memory/hindsight/adapter.py) | hindsight | One bank per timeline, 4,096-token recall budget |
| `grep` | [GrepMem](../memory/grepmem/adapter.py) | base | Interactive regex search over prior messages and tool outputs, 10 matches by default, 30 maximum |
| `state` | [StateMem](../memory/statemem/adapter.py) | base | Active entries and entries due for review, updated after each user turn |
| `everos` | [EverOS](../memory/everos/adapter.py) | everos | Hybrid search for 12 episodes and profile data |
| `graphrag` | [GraphRAG](../memory/graphrag/adapter.py) | rag | Standard index, 3,072-token chunks, 100-token overlap, local context for up to 12 entities |
| `dense` | [Text-Embedding-3-Small](../memory/dense/adapter.py) | base | Top 12 chunks by cosine similarity |
| `bm25` | [BM25](../memory/bm25/adapter.py) | base | Up to 12 positive matches, `k1=1.5`, `b=0.75` |
| `memorag` | [MemoRAG](../memory/memorag/adapter.py) | rag | Three hits per query over 2,048-token chunks, up to 12 after fusion |
| `none` | No Memory | base | Current request and workspace |
| `oracle` | [Oracle](../src/teamstatebench/protocol.py) | base | Authoritative current state or the database handoff note |

### Model gateway

The three task model IDs are `qwen3.8-flash`, `gpt-6-luna` and
`deepseek-v4.1-flash-1017`. All configurations except `qw120` and `gpt120`
use the last ID. Memory calls use `deepseek-v4.1-flash-1017` with thinking
disabled and `text-embedding-3-small` with 1,536 dimensions. The gateway
must serve streaming Responses for the task agents and, for the relevant
memory systems, Chat Completions and Embeddings. Check model availability
with your provider. The code does not substitute models.

In a dedicated terminal set `UPSTREAM_BASE_URL` and `UPSTREAM_API_KEY`
through your secret manager or shell environment. Use the OpenAI-compatible
base URL, optionally ending in `/v1`. For separate routes set both
`UPSTREAM_CHAT_BASE_URL` and `UPSTREAM_CHAT_API_KEY`, or both
`UPSTREAM_EMBEDDING_BASE_URL` and `UPSTREAM_EMBEDDING_API_KEY`.

```bash
work/venvs/base/bin/python environments/gateway_proxy.py 8765 16 --paper
```

The second positional argument caps concurrent requests. The agent uses
`http://host.docker.internal:8765/v1` with a placeholder token. Host
adapters use `http://127.0.0.1:8765/v1`. The two RAG SDKs in the `rag`
environment use `/rag/v1` on the same host to translate
`max_completion_tokens` for their chat endpoint. Leave `TSB_BASE_URL`
unset for this layout. A custom `TSB_BASE_URL` replaces the host adapter
route, and `--gateway` replaces the task container route. Retain the same
[request options](../environments/gateway_proxy.py) if using a different proxy.

Restrict port 8765 to loopback and the dedicated Docker network. The
proxy binds to all interfaces by default. Only the gateway process needs
upstream secrets. Keep those variables out of the service and runner shells.
GrepMem and database tasks also use temporary ports reachable by the
task containers. Restrict those ports to the same network.

### Memory services

Under `tsb run --memory`, the launcher starts and stops the required local
memory service. Hindsight still needs a dedicated PostgreSQL database with
pgvector. Set `HINDSIGHT_API_DATABASE_URL` in `.env` or the environment.
The launcher reserves ports 8898 and 8899 for Hindsight or 8011 for EverOS.
For that workflow, skip the manual service commands below.

**Manual setup.** Only `hindsight` and `everos` need persistent local servers. Use separate
terminals and leave the gateway running. For Hindsight provide a fresh
PostgreSQL database with pgvector and permission to create the schema.
For example, set `POSTGRES_PASSWORD` to a fresh URL-safe value on this host
and start a dedicated container.

```bash
docker run -d --name tsb-pg -p 127.0.0.1:55459:5432 \
  -e POSTGRES_USER=tsb -e POSTGRES_DB=tsb -e POSTGRES_PASSWORD pgvector/pgvector:pg16
docker exec tsb-pg pg_isready -U tsb -d tsb
```

Once PostgreSQL is ready, start Hindsight. For an existing instance set
`HINDSIGHT_API_DATABASE_URL` to its own connection string instead.

```bash
export HINDSIGHT_API_DATABASE_URL="postgresql://tsb:$POSTGRES_PASSWORD@127.0.0.1:55459/tsb"
work/venvs/hindsight/bin/python scripts/memory_service.py hindsight
```

Start EverOS separately. Its storage defaults to `work/services/everos/`.

```bash
work/venvs/everos/bin/python scripts/memory_service.py everos
```

Wait for `curl -f http://127.0.0.1:8898/health` and
`curl -f http://127.0.0.1:8011/health` to succeed. If you change the
ports, export the corresponding `HINDSIGHT_URL` or `EVEROS_URL` in the
runner shell. Hindsight also uses the port immediately following its API
port. [Service settings](../scripts/memory_service.py) select reciprocal
rank fusion for Hindsight and flush each EverOS session before retrieval.
The [Mem0](../memory/_study/mem0_chunks.py) and
[EverOS](../memory/_study/everos_chunks.py) embedding wrappers split
oversized inputs at Unicode boundaries and normalize a token-weighted
sum of their vectors. Inputs within 8,192 tokens follow the SDK path.

## Run and score

Live commands incur model charges. A short end-to-end test can use
one office timeline in a separate directory.

```bash
bash scripts/run_paper.sh bm25 --timelines WH-02 --work work/smoke
work/venvs/base/bin/tsb paper score --config bm25 --timelines WH-02 --work work/smoke
```

For the full main table run the following commands once the gateway
and both services are ready. The launcher processes methods sequentially.
It uses one worker by default. Choose `--workers` to fit local CPU, memory,
disk and provider limits. Within a timeline all memory updates are serial.
The controls `none` and `oracle` bypass memory operations but
still call the task model.

```bash
bash scripts/run_paper.sh --all --workers 2
work/venvs/base/bin/tsb paper score
```

To run just one method, replace `--all` with its key, for example
`bash scripts/run_paper.sh state`. For one verified row, run
`work/venvs/base/bin/tsb paper score --config state`. Complete configuration
sets include arithmetic family means computed before rounding. The
[scorer](evaluation.md#metrics) generates the table locally.

### Interruptions and integrity

The runner records an input and code fingerprint, fresh namespace,
ordered selection, CLI prompt hash, turn evidence and task receipts in
`work/paper/<key>/attempt-*/`. It checks the actual Codex user input
before accepting the turn. It rejects incomplete or duplicate trajectories,
modified submissions and mismatched packs. A valid timeout is judged on
the submitted workspace at the cutoff. A failed transport with no usable
turn cannot become a scored empty answer. Historical timeout reviews
require separate evidence of activity after reconnection. The launcher
does not generate exceptions to strict validation.

Score or resume a run with the original Git revision, selection and output directory.
For runs made before a code update, use a separate checkout and the saved method
directory. Replace `REVISION` with the commit used for that run.

```bash
git worktree add --detach ../tsb-original REVISION
cd ../tsb-original
uv sync
uv run tsb score /absolute/path/to/outputs/bm25
```

For an interrupted batch, run these commands in its original checkout.

```bash
bash scripts/run_paper.sh --all --workers 2 --retry-incomplete
work/venvs/base/bin/tsb paper score
```

A retry keeps complete timelines, starts unfinished ones from empty memory
and retains the old attempt locally. It can incur additional charges.
Only use this flag after the previous worker has exited. Use a different
`--work` path for a new experiment or subset. Never merge partial deliveries
from separate attempts. The convenience launcher and host proxy replace
machine-specific scheduling and credentials. The benchmark inputs,
adapter logic, prompts and scoring rules are fixed. Hosted inference can
vary across runs and provider revisions.

## Rebuild the dataset

From the checkout root, create a temporary directory and extract just the
original data. The preparation script normalizes the archived row keys and
applies [the release manifest](../data/timeline_ids.json) in a new directory.
The normal runner needs no extra tokenizer dependency. For
building or independently verifying blocks, use Python 3.12 with `tiktoken==0.14.0`
and an available `o200k_base` vocabulary.

```bash
set -eu
scratch="$(mktemp -d)"
git archive 6c1a72940bff6340ad8aedf1b334148e24b83fcd data | tar -x -C "$scratch"
python3.12 -B scripts/intervening/prepare_base.py --base "$scratch/data" --out "$scratch/selected"
python3.12 -B scripts/intervening/record.py --out "$scratch/bank.jsonl"
cmp "$scratch/bank.jsonl" data/intervening/sessions.jsonl
python3.12 -B scripts/intervening/build.py --base "$scratch/selected" \
    --bank "$scratch/bank.jsonl" --out "$scratch/rebuilt"
diff -r -x README.md "$scratch/rebuilt" data
python3.12 -B scripts/intervening/verify.py --base "$scratch/selected" --report "$scratch/audit.json"
PYTHONPATH=src python3.12 -m teamstatebench check
PYTHONPATH=src python3.12 -m pytest tests -q
```

The verifier compares all original slots, task metadata, prompts, answers,
class-specific Oracle inputs and all 205 merged Oracle messages with the base
data. It also checks the 58 block boundaries and full token counts. These are
structural checks. A model run additionally tests the agent's ability to act on
the supplied information.
