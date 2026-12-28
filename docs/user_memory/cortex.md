# Cortex CLI

[User Memory](./README.md) · [中文说明](./cortex_zh.md) · [Environment template](../../env_examples/.env.cortex)

## Requirements

Follow the [User Memory setup](./README.md) and prepare the datasets for your
run. Use a native Cortex 0.9.3 CLI on the same machine as the Python process.
The adapter was tested with a development build at `55393148`. The CLI must
report `cortex 0.9.3` and support `object context-pack --session-rank --transcript-jsonl`.
The 0.9.0 package lacks this command. The adapter does not install Cortex.

```bash
cp env_examples/.env.cortex .env.cortex-smoke
chmod 600 .env.cortex-smoke
```

Set `CORTEX_CLI` to the absolute executable path. Point `CORTEX_SCRATCH_DIR`
at an empty or nonexistent absolute directory under a private, writable parent.
Use native paths without symlinks. In WSL use a Linux binary and Linux storage.
Keep one scratch directory and one distinct `--version` per dataset and run.
Always resume with the matching pair. Old checkpoints with a fresh store can
silently skip ingestion. Use only one writer process per user.

The scratch store contains **plaintext benchmark transcripts**. Use only
public evaluation inputs. Never point it at an existing Cortex installation's
data directory. The adapter uses its own configuration and separate stores
per benchmark user. It needs no server, model endpoint or credentials for
ingestion and retrieval. Cleanup deletes the selected evaluation user's
entire scratch store. Streaming deletes it after the search checkpoint.

## Retrieval only

Run two LongMemEval-S cases (inclusive indices) with add, search and cleanup.
This smoke test passed on Linux with Python 3.12 and the native build above.

```bash
bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-smoke \
  --version cortex_smoke --streaming 1 --start-idx 0 --end-idx 1 --top-k 20 --to-step 2
```

For full retrieval, copy the template to `.env.cortex-lme` and
`.env.cortex-locomo`, set the executable and assign **two new directories**.

```bash
bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-lme \
  --version native_s2 --workers 3 --top-k 20 --num-runs 1 --to-step 2
bash scripts/run_locomo_eval.sh --lib cortex --env .env.cortex-locomo \
  --version native_l2 --workers 2 --top-k 20 --num-runs 1 --to-step 2
```

Check the status counts and failures in each `*_search_status.json` before
continuing. These commands stop before model calls. To generate answers and
grades, configure the answer and evaluation endpoints and keys in each private
file. Replace `--to-step 2` with `--from-step 3` on the matching full command.
This sends benchmark content to those providers and may incur charges.
Keep credential files and unredacted outputs out of Git.

## What reaches the reader

The adapter writes timestamp, role and text per message. It escapes embedded
U+FEFF characters in JSON so decoding recovers the original text. Oversized messages are
split into ordered fragments with the same role and time when a serialized row
exceeds 36,000 characters or 64 KiB. It uses the CLI's lexical session ranking
with no embeddings, compaction or generated answers. `CORTEX_MAX_CHARS`
(1–36,000, default 36,000) bounds the native evidence pack in characters.
The adapter checks citations against the stored bytes, takes up to `TOPK`
(default 20) ranked passages and renders them in pack order.

LoCoMo stores both speakers and supplied image captions in a shared transcript.
The standard response step merges identical speaker sections. Count the actual
answer prompt tokens separately from the native pack size. Historical Cortex
runs with semantic retrieval and different models do not measure this adapter.

## Result provenance

[Algol's run records, settings and verifier](./cortex_runs/README.md) cover
the cleaned LongMemEval-S file and LoCoMo categories 1–4. Both public sets were
used for development. See the [cross-benchmark table](./results.md#result-summary)
for results. These runs used a local 0.9.3 CLI, the recommended dated OpenAI
reader and judge, and the repository's standard prompts. The memory backend
used no generative model. The matching 0.9.3 binary is pending [public release](https://github.com/0ryant/cortex-releases/releases).
You can verify the records offline now. A complete rerun requires that binary.

For an independent run, first complete the two full retrieval commands above.
In the separate private files set `ANSWER_API_KEY` and `EVAL_API_KEY` and
use the model identifiers and provider endpoints in the template.
Set `LLM_MAX_RETRIES=3` and `LLM_TIMEOUT_SECONDS=180`. The following steps
send the questions, context and grading data to the configured provider
and incur charges. Set a budget first. Keep private answers and saved
prompts out of Git.

```bash
for step in 3 4 5; do
  stop=(--to-step "$step")
  if [[ "$step" == 5 ]]; then stop=(); fi
  bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-lme \
    --version native_s2 --workers 3 --top-k 20 --num-runs 1 \
    --llm-workers 6 --save-model-input 1 --from-step "$step" "${stop[@]}" || break
  bash scripts/run_locomo_eval.sh --lib cortex --env .env.cortex-locomo \
    --version native_l2 --workers 2 --top-k 20 --num-runs 1 \
    --llm-workers 6 --save-model-input 1 --from-step "$step" "${stop[@]}" || break
done
```

The recorded run used a local gateway for metering and a combined spending
cap. This example connects directly to the configured endpoints and **does
not enforce a cap**. Authentication, private paths and the transport URL
can differ for a replay. Keep the same search results and `--version` across
steps. Disable all skip-on-failure flags. Verify both status files and
coverage after each stage before reporting scores.
