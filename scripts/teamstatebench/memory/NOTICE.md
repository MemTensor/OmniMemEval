# Adapter provenance

The main-table entry point is [paper.py](../src/teamstatebench/paper.py).
The adapters retain the study's update, retrieval and context formatting
logic. Standalone entry points replace private routing, paths and service
names. The shared task agent and the benchmark checkers run separately.

- [GrepMem at b7e3744](https://github.com/limenlp/GrepMem/tree/b7e3744c2f7489feac4060b379be6936960dc7bd).
  The [search implementation](_study/grepmem/__init__.py) contains the
  selected constants and functions from `agents/common.py`. A local
  helper exposes only regex search over the visible prefix. The application
  agent is the benchmark's Codex CLI. [MIT license](_study/grepmem/LICENSE).
- [StateMem at 2ef4b6b](https://github.com/emmatliu/statemem/tree/2ef4b6b9b7a7008b6a3b62e156c78d5e238d281f).
  The [state library](_study/statemem) supplies the encoder, store and
  rechecker. The adapter maps sessions to user turns and propagates
  encoder failures. [MIT license](_study/statemem/LICENSE).
- [MemoryArena at 6cd9de1](https://github.com/ZexueHe/MemoryArena/tree/6cd9de14b71915e39ac742a20dc33785e14b6aab/memory/memory_systems/MemoRAG).
  The [MemoRAG implementation](_study/memorag) adapts the API-backed
  model and prompt templates, uses a local NumPy cosine index and adds
  partitioned clue generation and rank fusion. [Apache License 2.0](_study/memorag/LICENSE).

Other methods use external distributions installed from the
[environment specifications](../environments/requirements). GraphRAG initializes its own
templates from the pinned release. The wrapper checks their digests
before building a fresh index. See the [reproduction guide](../docs/reproduction.md)
for system-specific budgets, services and model settings.
