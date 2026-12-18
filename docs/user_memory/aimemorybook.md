# AI-Memory-Book

[User Memory](./README.md) · [中文说明](./aimemorybook_zh.md) ·
[Environment template](../../env_examples/.env.aimemorybook)

## Local setup and smoke check

Use a dedicated Python 3.12 environment on Linux with SQLite FTS5.
The adapter reads the [pinned source](https://github.com/Afloat16/AI-Memory-Book/tree/405299b978c5a01f7e6eb62ad494e5d9472fb59c)
including its benchmark modules. From the OmniMemEval root, with the
[cleaned LongMemEval-S data](../../data/longmemeval/README.md) prepared locally, run

```bash
python -m pip install -r requirements-dev.txt
git clone https://github.com/Afloat16/AI-Memory-Book.git ../book-omni
git -C ../book-omni checkout --detach 405299b978c5a01f7e6eb62ad494e5d9472fb59c
export BOOK="$(cd ../book-omni && pwd)"
export LC_ALL=C.UTF-8 PYTHONPATH="$BOOK:$BOOK/src:$PWD/scripts"
./scripts/run_lme_eval.sh --lib aimemorybook --env env_examples/.env.aimemorybook \
  --version aimemorybook_smoke --streaming 1 --start-idx 0 --end-idx 0 \
  --wait-after-ingest 0 --to-step 2
```

This offline check completed initial cleanup, per-session ingestion, retrieval
and final cleanup on conversation 0 with Python 3.12.16 and SQLite 3.55.0.
It generates no answers or scores. Give each run a new version and a private,
empty `AIMEMORYBOOK_DIR` in its own copy of the template. SQLite and harness
logs can contain raw text. Deletion removes rows for one user only.

## Retrieval and answer modes

SQLite stages turns in ingestion order. A repeated session key within a user
is idempotent only for identical normalized turns and date. For each search
the backend rebuilds a local index for that user. Retrieval receives the
question, source dates in UTC to the minute, roles and text. It selects
whole turns within 58,000 UTF-8 bytes of compact JSON history. `TOPK=2000`
caps the number of dated groups after chronological rendering. The byte
limit excludes the answer prompt and optional calendar annotations.
LoCoMo uses one shared store per conversation and keeps speaker names and
image captions. Both participants receive the same user-turn priority.

- `AIMEMORYBOOK_READER=0` uses the standard answer stage. Hosted runs need the
  [track dependencies and model configuration](./README.md) and can incur
  charges. LoCoMo always uses this answer path.
- `AIMEMORYBOOK_READER=1` enables a separate, backend-generated answer
  through `reflect_answer` in the
  [LongMemEval replay driver](https://github.com/Afloat16/AI-Memory-Book/tree/405299b978c5a01f7e6eb62ad494e5d9472fb59c/benchmarks/omni22).
  Its answer model and prompt differ from the standard setup. This driver
  runs the upstream per-session add, search and response functions and
  uses a temporary database for each conversation. It adds calendar hints
  derived from retrieved turns and the question date. The answer model
  receives no reference answers, question IDs or categories.

To prepare all 500 prompts locally with the exports above, run

```bash
export OMNI_DIR="$PWD/results/aimemorybook-queue"
export LME_DATA="$PWD/data/longmemeval/longmemeval_s_cleaned.json"
python "$BOOK/benchmarks/omni22/run_pipeline.py" prepare
```

Keep the queue private. Preparation uses a temporary marker for each response.
Never score or resume from those markers. Replay requires complete matching
reader and judge records in `$OMNI_DIR/results.json`. Use
`python "$BOOK/benchmarks/omni22/run_pipeline.py" replay` to rebuild
the prompts, verify the keys and compute scores with the pinned grader and
metric. The separate paid runner encrypts its output for the certificate
beside it. A new independent run needs the operator's own certificate and
private key for recovery. No credentials are needed by the local adapter.

## Result provenance

Afloat16 ran LongMemEval-S on December 18, 2026 with the
[adapter revision](https://github.com/Afloat16/OmniMemEval/tree/5b63b06416232e50b93c07e34193681d1ea90945).
The [report and per-question audit](https://github.com/Afloat16/AI-Memory-Book/tree/4e058d4eabf25b4cc7c4ae392ac2087ed998c4b1/benchmarks/reports/round22-20261218/omni)
include exact commands, environment, data revision, usage and a standalone
arithmetic verifier. The result uses per-session ingestion, top-k 2000,
the native CPU backend and the optional direct answer path above.

The reader used OpenAI gpt-6.2-sol with high reasoning, original selected
turns and date hints. The context column includes the entire reader input
including the custom instructions, 6,690,623 tokens across 500 calls.
The default judge prompt used gpt-4o-mini-2024-07-18 at temperature zero
once per answer. No exclusions, retries or score-selected reruns.
The public dataset informed earlier retrieval experiments. The answer
model, prompt and evidence budget differ from the recommended setup.
The separate original LongMemEval prompt is outside this table.

### PersonaMem v2

Afloat16 ran the [frozen local reader](https://github.com/Afloat16/AI-Memory-Book/tree/aab01d3872b17846aa3c694990cbdfb41cfdf56e/benchmarks/omni22/pm)
on December 18, 2026 with the [same adapter](https://github.com/Afloat16/OmniMemEval/tree/5b63b06416232e50b93c07e34193681d1ea90945).
The [reproduction package](https://github.com/Afloat16/AI-Memory-Book/tree/7b4a4080ef51c2b215d06cec12cf61187328c2f1/benchmarks/reports/round22-20261218/pm/) includes the exact commands in
`METHODS.md`, split checksums, training receipt, option letters, per-question
verdicts and an independent verifier. This run needs no hosted API.

The [32K text histories](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba)
were processed separately for all 200 people, in 20-message chunks without
system messages or empty turns. Native CPU retrieval used the question
alone with top-k 2000 and the 58,000-byte history limit. Leave
`AIMEMORYBOOK_DIALOGUE` unset for this run. With
`AIMEMORYBOOK_READER=0`, the upstream response stage sends its original
prompt to a local client. Only this stage sees the four shuffled options.
A logistic classifier scores option wording and overlap with the question.
It adjusts scores using retrieved user statements and explicit requests
to forget. This heuristic can miss indirect retractions.

The training and benchmark tables share one persona ID and its 32K history
path. All 20 training rows for that person were excluded. The fit also
excluded 1,758 training rows linked to the development cohort and ten
other invalid training rows. It used 16,761 questions from 721 people.
Development compared reader variants on 225 questions from 78 separate
validation users. Every benchmark question received exactly one answer
after the prompt hashes were fixed. Upstream option matching counted
2,718 correct out of 5,000, with no skips, failures, timeouts or exclusions.
The supervised reader differs from the recommended hosted answer model.

## Shared dialogue selection

For LoCoMo only, set `AIMEMORYBOOK_DIALOGUE=1` and
`AIMEMORYBOOK_READER=0` with the
[dialogue checkout](https://github.com/Afloat16/AI-Memory-Book/tree/d4d5d26da7850c4bb05d7cb0801b7400dda090cb/benchmarks/omni_locomo).
This optional mode uses a 20,000-byte first pass, then adds up to
25,000 bytes of neighboring exchanges and recurring terms. Both speakers
have equal priority. Only the question is used for search. Use top-k 2000.
Keep this option unset for all other tasks.

Afloat16 ran all four non-adversarial LoCoMo categories on December 18,
2026. See the [per-question report](https://github.com/Afloat16/AI-Memory-Book/tree/90f656d3a1294e987c294eb4c99202b3f686c691/benchmarks/reports/round22-20261218/locomo/)
for LoCoMo attribution, commands, settings and arithmetic checks.
The upstream reader message went to gpt-6.1-terra with high reasoning
via Responses. The standard gpt-4o-mini-2024-07-18 judge prompt marked
1,399/1,540 correct in one pass. All repeated questions were retained.
No failed or skipped calls. Context counts cover 16,834,254 reader input
tokens over 1,540 requests. Source coverage on the public data informed
the larger retrieval budget. No answer was selected across runs.

## BEAM selection

Set `AIMEMORYBOOK_PAIRED=1` only for BEAM 100K with the
[paired reader checkout](https://github.com/Afloat16/AI-Memory-Book/tree/2280a46bff680ba4fab9ff72e0de2c82dcff2d09/benchmarks/omni_beam).
Use `AIMEMORYBOOK_DIALOGUE=0` and `AIMEMORYBOOK_READER=0`.
The paired selector keeps dated original turns within 58,000 bytes.
For other tasks leave AIMEMORYBOOK_PAIRED off.

On December 18, 2026, Afloat16 completed all 400 BEAM 100K questions.
The [audit, commands and attribution](https://github.com/Afloat16/AI-Memory-Book/tree/e26a8be0d6fb45a8e90568f9321beceecc25f4bd/benchmarks/reports/round22-20261218/beam100k/)
cover one pass using the standard answer prompt via Responses with
gpt-6.1-terra high, then gpt-4o-mini-2024-07-18 at temperature zero for
838 rubric checks and 40 ordering checks. No failures or replacements.
Mean nugget score was 75.90 with population SD 30.55. Mean reader input
includes instructions. The public source-coverage comparison informed
the paired selector.

### BEAM 10M

Set `AIMEMORYBOOK_TEN=1` only for the BEAM 10M driver, leaving the other
optional modes disabled. This mode reuses a local index for repeated queries
against an identical user snapshot. Before calling the upstream ingest
function, split each flattened session at changes of its nonempty time
anchor and keep an undated prefix with its first anchored block. This
preserves source order and avoids assigning a single date to a multi-day
session. The 921 blocks contain all 208,696 messages. The selector returns
up to 200 excerpts within 38,000 UTF-8 bytes per question. Use the product's
[BEAM 10M pipeline](https://github.com/Afloat16/AI-Memory-Book/blob/030b800fc940b5c60a3f6763d8e01bc98f850f79/benchmarks/omni_beam10/PIPELINE.md) for setup, queue verification and
replay.

Afloat16 completed 200 questions on December 18, 2026, using the
original BEAM prompt with gpt-6-luna high. Two requests yielded no text.
The [full run report](https://github.com/Afloat16/AI-Memory-Book/tree/7c9e20702c1a9fa01ab5e7945decf8b162b069c1/benchmarks/reports/round22-20261218/beam10m/)
documents the 18 completed answers kept verbatim, the increased output
limit for all 182 missing answers and one subsequent judgment pass.
The standard gpt-4o-mini-2024-07-18 grader handled 419 calls without
a parse failure. The mean score was 60.31 with population SD 38.25.
The input mean includes instructions.

### HaluMem-Medium

Afloat16 prepared all 3,467 questions from 20 users with the
[frozen HaluMem driver](https://github.com/Afloat16/AI-Memory-Book/tree/d225f7adeeb098b22957bdb431046943eae22c82/benchmarks/omni_halu).
The [run report](https://github.com/Afloat16/AI-Memory-Book/tree/31c7cd97205300f1225cd57742fa5a4bfabeeddc/benchmarks/reports/round22-20261218/halumem/) includes hashes, replay commands,
model settings and coverage. Use `AIMEMORYBOOK_HALU=1` with the direct
reader, paired, dialogue and BEAM 10M switches off. The client reuses a
native index for one unchanged user history. It returns dated arrays of
role and text pairs. The 14,600-byte budget covers the UTF-8 history with
line separators, before the answer prompt, and top-k is 200 session groups.

The first public history informed a free retrieval comparison. The full
queue retains all 278 repeated prompt occurrences separately. The reader
uses the original answer prompt with gpt-6-luna at medium reasoning
effort, which differs from the recommended model. The standard judge
prompt uses gpt-4o-mini-2024-07-18 at temperature zero. This table covers
QA accuracy only. The original HaluMem evaluation also includes extraction
and memory updates.

The upstream QA metric counted 2,840 of 3,467 correct (81.92%).
Afloat16 ran all items on December 18, 2026. The 6,934 calls included
one answer and one judgment per index. There were no failed calls or
exclusions. The reported context mean covers the full reader input.
