# Baselines and memory plugins

## Plugin interface

Copy [examples/my_memory.py](../examples/my_memory.py) and implement `MyMemory`.
The runner constructs this class without arguments. An existing `create()`
factory takes precedence if the file provides one.

```python
class MyMemory:
    def write(self, timeline_id, session_id, date, messages):
        """Store this batch and make it searchable."""
        raise NotImplementedError

    def query(self, timeline_id, text) -> str:
        """Return context for this prompt, or an empty string."""
        raise NotImplementedError
```

- Isolate every full `timeline_id` such as `team_update/click-11`. Never share memory
  between timelines. Use `session_id` together with the timeline key.
- `date` is the session date. Each message is a dictionary with `role` (`user` or
  `assistant`) and `content`. Messages include tool calls and returns in order.
  Wait for asynchronous indexing before returning from `write` so a query can
  immediately retrieve the new information.
- `text` contains the first 1,500 characters of the judged prompt. Return the text
  to place in the [memory block](evaluation.md#write-and-query-protocol) or `""`.
- The plugin runs in the host runner process and can use its own models, vector
  stores and services. Several threads can call both methods concurrently across
  timelines. Calls within one timeline are serial.
- With `tsb run --memory`, `--resume` restarts unfinished timelines in a new
  attempt. Partition persistent stores by `TSB_NS` and `timeline_id` or put
  them under `TSB_MEM_DIR`.

## Model client

`tsb run --memory my_memory.py` makes the model selections available to
[`MemoryClient`](../src/teamstatebench/client.py) in the adapter process.
Construct the client in `MyMemory.__init__`. These calls are optional and
consume your provider quota.

```python
from teamstatebench import MemoryClient

client = MemoryClient()
notes = ["first note", "second note"]
vectors = client.embed(notes)
summary = client.chat([
    {"role": "system", "content": "Summarize the project notes."},
    {"role": "user", "content": "\n".join(notes)},
])
```

`chat` returns the text of the first completion. It accepts non-streaming
Chat Completions parameters such as `temperature`. `embed` returns a list
of vectors in input order. Choose the models with `--memory-model` and
`--embedding-model`. The client uses the [configured routes](commands.md#model-routes)
and needs no extra SDK. The task agent receives only the string returned by `query`.

## Built-in controls

Use `tsb dryrun --memory` to inspect retrieval on frozen sessions.
For a scored run, use `tsb run --memory` with a [paper key](reproduction.md#python-environments).

| Dry run | Scored run | Behavior |
|---|---|---|
| `none` | `none` | No memory block |
| `bm25` | `bm25` | Rank 6,000-character chunks and return up to 12 positive matches in chronological order |
| `oracle` | `oracle` | Supply the applicable versions or the original M2 database note |
| `long-context` | `ds120`, `gpt120`, `qw120` | Keep the latest 120,000 history tokens, including commands and tool returns |

The sliding window uses `o200k_base` from `pip install -e '.[context]'`. The first
load may download the vocabulary. Long Context removes NULs, masks common
credential formats and preserves UTF-8 boundaries. Reserve extra space for the
system prompt, current request, tools and model output.

## Reference plugins

See the [paper runner](reproduction.md#python-environments) for the 15
main-table configurations, pinned dependencies and retrieval budgets.
`tsb paper run` loads the correct adapter and model and enables the
study wrappers for long embeddings and shared sessions. Run custom
plugins with the ordinary `tsb run` command.

The plugin API also supports two extensions used by the paper. A plugin
with `whole_session = True` implements `ingest` with the same signature
as `write`. It receives every message in one session at a time. A plugin
with `full_history = True` receives messages before the default 3,000
character cut. GrepMem uses both features and exposes a per-task
`grep_history` command. Long context also receives full messages.

## Configuration

[The shared adapter code](../memory/_common.py) reads environment variables.
Configure external services separately for the models they call.

| Variable | Default | Purpose |
|---|---|---|
| `TSB_BASE_URL` | `http://127.0.0.1:8765/v1` | OpenAI-compatible chat and embedding endpoint for adapters that call models directly |
| `TSB_API_KEY` | `local` | Placeholder for the forwarding proxy |
| `TSB_LLM` | `deepseek-v4.1-flash-1017` | Memory-system chat model |
| `TSB_EMB` | `text-embedding-3-small` | Embedding model |
| `TSB_EMB_DIMS` | `1536` | mem0 Qdrant dimensions, which must match embedding output. Use fresh storage when changing dimensions. |
| `TSB_TOPK` | `12` | Number of retrieval results requested |
| `TSB_NS` | `team_state_bench` | Service namespace for Hindsight and EverOS |
| `TSB_MEM_DIR` | `work/mem` | Local storage root for mem0 |

The ordinary batched interface uses a 24,000-character content budget.
The paper runner calls `ingest` directly for the six external memory
adapters, avoiding a partial flush during concurrent writes. Keep every
experiment in a fresh namespace, including after a dry run.

See [usage by role](commands.md#score) for task, memory and embedding token counts.
