# Environment Configuration Examples

This directory contains product-specific environment templates for the public
OmniMemEval adapter layer. The open-source benchmark pipelines currently include
LoCoMo, LongMemEval, BEAM, PersonaMem v2, and HaluMem.

Agent Memory Evaluation uses a separate template, `.env.agent`, for OpenClaw,
judge, evaluation, and embedding credentials. This keeps agent-runtime settings
separate from User Memory backend credentials such as `.env.memos`.

Track guides:

- [User Memory Evaluation](../docs/user_memory/README.md)
- [Agent Memory Evaluation](../docs/agent_memory/README.md)

## Quick Start

```bash
cp env_examples/.env.memos .env.memos
```

Fill in the required fields:

- Memory product credentials, for example `MEMOS_API_KEY` or `MEM0_API_KEY`.
- `ANSWER_MODEL`, `ANSWER_API_KEY`, `ANSWER_BASE_URL`.
- `EVAL_MODEL`, `EVAL_API_KEY`, `EVAL_BASE_URL`.

Then run one of the benchmark entrypoints:

```bash
./scripts/run_locomo_eval.sh --lib memos --env .env.memos
./scripts/run_lme_eval.sh --lib memos --env .env.memos
./scripts/run_beam_eval.sh --lib memos --env .env.memos
./scripts/run_pmv2_eval.sh --lib memos --env .env.memos
./scripts/run_halumem_eval.sh --lib memos --env .env.memos
```

See [PARAMETERS.md](./PARAMETERS.md) for shared runner, benchmark-specific,
and LLM settings.

## Available Templates

| File | Purpose |
|------|---------|
| `.env.memos` | MemOS |
| `.env.mem0` | Mem0 |
| `.env.zep` | Zep |
| `.env.supermemory` | Supermemory |
| `.env.everos` | EverOS |
| `.env.letta` | Letta |
| `.env.hindsight` | Hindsight |
| `.env.graphiti` | Graphiti local/self-hosted |
| `.env.cognee` | Cognee |
| `.env.viking` | Viking Memory |
| `.env.memori` | Memori |
| `.env.memmachine` | MemMachine |
| `.env.memorylake` | MemoryLake |
| `.env.backboard` | Backboard.io |
| `.env.mem9` | mem9 |
| `.env.lcmx` | [LCM-X setup and run configuration](../docs/user_memory/lcmx.md) |
| `.env.maasv` | [Maasv setup and run configuration](../docs/user_memory/maasv.md) |
| `.env.threadatlas` | [ThreadAtlas setup and run configuration](../docs/user_memory/threadatlas.md) |
| `.env.cachly` | [cachly setup and run configuration](../docs/user_memory/cachly.md) |
| `.env.cpersona` | [CPersona setup and run configuration](../docs/user_memory/cpersona.md) |
| `.env.excellent` | [Excellent setup and run configuration](../docs/user_memory/excellent.md) |
| `.env.counterparts` | [Counterparts setup and run configuration](../docs/user_memory/counterparts.md) |
| `.env.aimemorybook` | [AI-Memory-Book setup and run configuration](../docs/user_memory/aimemorybook.md) |
| `.env.loom` | [ClickHouse Loom setup and run configuration](../docs/user_memory/loom.md) |
| `.env.kyb` | [KYB setup and run configuration](../docs/user_memory/kyb.md) / [中文](../docs/user_memory/kyb_zh.md) |
| `.env.basira` | [Basira setup and two-user check](../docs/user_memory/basira.md) / [中文](../docs/user_memory/basira_zh.md) |
| `.env.agent` | Agent Memory Evaluation / AgentBench |
| `.env.agent.loom` | ClickHouse Loom settings for Agent Memory Evaluation (pass with `--env`) |

Templates include only placeholders and public defaults. Do not commit real
`.env.*` files at the repository root.
