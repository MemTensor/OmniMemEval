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

#### December 23, 2026 · supervised option ranking

Afloat16 evaluated all 5,000 questions from 200 people using the same
[32K text data](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba)
as the December 18 run and [OmniMemEval f3d8d35](https://github.com/MemTensor/OmniMemEval/tree/f3d8d35cfce8aead40e028eaea243f0fc25a162a).
The [audit and scores](https://github.com/Afloat16/AI-Memory-Book/tree/d6b1d65f7d1f286e6d4f279c3dd358f855f609d3/benchmarks/reports/round24-20261223/pm)
and [commands, dependencies and configuration](https://github.com/Afloat16/AI-Memory-Book/tree/d6b1d65f7d1f286e6d4f279c3dd358f855f609d3/benchmarks/reports/round24-20261223/pm/METHODS.md)
include an offline verifier and instructions for both preparation paths.

The local CPU run reused a separate search index for each person with
20-message chunks, question-only search, top-k 2000 and a 58,000-byte
history limit. This accelerated preparation skipped repeated adapter
ingestion. All 5,000 rendered prompt hashes matched the previous adapter
run in order, including the shuffled options. An interrupted adapter
preparation was discarded before answering. The original response and
metric modules matched **4,153 of 5,000** answers (83.06%) with one
prediction per item and no failures, retries, skips or exclusions.
The score weights each question equally. No hosted model or judge was used.

The [frozen reader](https://github.com/Afloat16/AI-Memory-Book/tree/11ecb8ce913095604df4447dd36bbc377e737737/benchmarks/round24)
combines logistic scores from four folds grouped by history with a
LambdaRank model comparing choice wording, question overlap and evidence
in retrieved user turns. Training used 16,761 questions from 721 people
after removing 20 training rows overlapping benchmark users, 1,758
overlapping development users and ten malformed rows. On 225 questions
from 78 separate validation users the reader got 188 correct with history
and 181 without it.

In a separate post-run control the same fitted reader scored **4,061/5,000
(81.22%)** with all history features suppressed. Adding retrieval corrected
205 errors and introduced 113 for a net gain of 1.84 points. The much
larger change from the previous 54.36% mainly reflects the supervised
reader. The public set informed earlier development. Direct comparisons
with zero-shot answer models require caution.

#### December 18, 2026 · previous reader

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

Afloat16 evaluated four updated retrieval modes on December 18, 2026.
These are contributor runs on public development data. The
[earlier public evaluations](https://github.com/Afloat16/OmniMemEval/blob/b8385a72132317c63a0a51c0b8c59fb0bfa6805c/docs/user_memory/aimemorybook.md#shared-dialogue-selection) informed
the changes. The tables include the new LoCoMo, BEAM 10M and HaluMem runs.
BEAM 100K retains its complete paired run. The four-mode evaluation
did not include LongMemEval-S or PersonaMem v2. Their separate runs are documented above.

For these four modes use the [combined retrieval checkout](https://github.com/Afloat16/AI-Memory-Book/tree/fe403d194fc95a45bc31733a8428855133f7bdc8)
with the project root and its src directory on PYTHONPATH. Each linked
report contains an exact per-task checkout, data attribution, commands,
coverage, request hashes and a script for checking the per-item arithmetic.
Use a fresh store, set `AIMEMORYBOOK_READER=0`, and enable only the
switch indicated for that dataset. Do not combine modes.

The three completed updates use the upstream answer message and a separate task-specific
instruction file in the Responses API. The reader uses high reasoning
effort. The standard judge messages go to gpt-4o-mini-2024-07-18 at
temperature zero after all answers are fixed. All repeated prompts count
at their original positions. Each index has one answer and one retained set of judgments. Context tokens count the full input, including
instructions. Different readers, settings and budgets limit comparisons.

[LoCoMo](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo) uses `AIMEMORYBOOK_DIALOGUE=1` and top-k 2000.
The selector keeps complete attributed turns with captions. It follows
related exchanges and looks for supporting statements in other sessions
within 45,000 UTF-8 bytes. With gpt-6.2-sol, 1,419/1,540 questions in the
four non-adversarial categories were correct (92.14%, 11,060 mean input
tokens). The earlier result was 1,399/1,540 with gpt-6.1-terra.

## BEAM selection

[BEAM 100K](https://github.com/Afloat16/AI-Memory-Book/tree/445a7f0ea13d4648b69684acfe0a73ab688d1f43/benchmarks/reports/round22-20261218/beam100k)
retains the complete paired run. Set `AIMEMORYBOOK_PAIRED=1` and top-k 200
with a 58,000-byte limit. It used the original reader prompt, gpt-6.1-terra
high and the standard judge. The score over 400 questions and 878 judgments
was 75.90 with population SD 30.55 and 13,353 mean input tokens.

An [archive development run](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/beam100k) used
`AIMEMORYBOOK_ARCHIVE=1`, gpt-6.2-sol high and a 70,000-byte context.
It retained all 377 completed answers from a checkpoint and filled 23
missing answers before grading. The judge hit rate limits. At the linked
checkpoint 374 questions had complete lists and 26 remained unresolved.
The development checkpoint contributes no score to the table.

### BEAM 10M

[BEAM 10M](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/beam10m) uses `AIMEMORYBOOK_TEN=1` and top-k 200.
Split each flattened session when the nonempty date changes, keeping
an initial undated prefix with the first date. This preserves all 208,696
messages in 921 groups. Reuse the index within one unchanged user archive.
The selector adds earlier and later mentions of rare terms and nearby
updates, returning dated excerpts in up to 104,000 bytes. The single
gpt-6.2-sol run scored 68.29 with population SD 36.22 on 200 questions and
419 judgments (26,540 mean input tokens). The earlier run scored 60.31
with gpt-6-luna and a 38,000-byte history.

### HaluMem-Medium

[HaluMem-Medium](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/halumem) uses `AIMEMORYBOOK_HALU=1` and top-k 200.
Reuse the native index for one unchanged user history. A 14,600-byte
first pass keeps whole turns. The selector follows updates and corrections
up to a total of 24,600 bytes. This evaluation covers QA only, excluding
the original extraction and update tasks. The gpt-6.1-terra reader
answered 2,904/3,467 correctly (83.76%, 5,603 mean input tokens). All 20
users and 278 repeated prompt occurrences were retained. The earlier
gpt-6-luna run scored 81.92%.
