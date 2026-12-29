# Cortex published reference results

Algol (Ryan Tilcock) ran these evaluations with local Cortex development builds
and external readers and judges in December 2026. The [original report](https://github.com/0ryant/cortex-releases/blob/f4fd881d0fb27c0e1b8f72b2904907a7fde1428b/docs/plugins/BENCHMARKS.md)
describes development on these public questions. The scores measure each complete
workflow. They do not establish a ranking against the shared OmniMemEval pipeline.

| Benchmark | Scope | Reader | Judge | Correct | Accuracy |
| --- | --- | --- | --- | ---: | ---: |
| [LongMemEval-S](#longmemeval-s) | Cleaned S, all six types | Claude Sonnet | Claude Haiku | 492/500 | 98.40% |
| [LoCoMo](#locomo) | Ten conversations, non-adversarial categories 1–4 | Claude Opus 5.6 | GPT-4o mini | 1,482/1,540 | 96.23% |

## Verify the results

Run from the repository root with Python 3.11 or 3.12. The first command checks
the two ledgers and recomputes every percentage without credentials or model
calls. The second also checks both dataset checksums and compares every ID and
category in source order. It requires the original [data files](../../../THIRD_PARTY_NOTICES.md).

```bash
python docs/user_memory/cortex_reference/verify.py
python docs/user_memory/cortex_reference/verify.py --data-dir data
```

- [LongMemEval-S scores](./longmemeval_s.jsonl) use the original question IDs.
- [LoCoMo scores](./locomo.jsonl) use `sample_id:qa_index`. The index starts at
  zero in the full conversation's QA list, before filtering category 5.
- [Summary and SHA-256 digests](./summary.json) use `[correct, evaluated]` pairs.
  Archive digests identify the external scripts and prompt versions used.
  `ASK` and `SYSTEM` are hashes of the decoded UTF-8 prompt strings.

One saved binary grade per question enters each headline. Divide the number
correct by the number evaluated and round once for display. All in-scope items
have a final answer and grade. There are zero final failures, timeouts, skips
or exclusions within each stated scope. The archives do not give a complete
count of transient retries. Neither row reports Context Tokens because the
archives lack complete answer call accounting.

These score files omit conversations, questions, answers and private paths.
They support coverage and arithmetic checks. Independent regrading would
require the original responses. The external harnesses were archived as files
without a separately verified Git revision. The digests identify those exact
versions. The Cortex revisions identify the backend only. The original dependency locks
were not retained. Commands below
describe the preserved invocations with local paths and per-question values
parameterized. The original orchestrator and full command logs are unavailable.

## LongMemEval-S

On 24 December, Cortex `59a68074c34cc0a8419b7d7be744eb09ff341f83` ran
locally on Linux with Ollama `bge-small-en-v1.5` (384 dimensions). The cleaned
LongMemEval-S file supplied the original keys without corrections. A long
message exceeding the import threshold was split into 14,000-character parts.
The reader received a compact session-ranked pack with a question-day cutoff
and a 64,000-character limit. The archived `run_s_final.py` retrieval call was
equivalent to the following for the reported budget.

```bash
"$RC" --json object context-pack --workspace-id "$workspace" --query "$question" \
  --max-context-chars 64000 --session-rank --compact --asked-on "$day" --semantic
```

The reader prompt asked for brief answers, date resolution, deduplication before
counting, the latest fact before the cutoff, user preferences and abstention
when evidence was missing. Fifty randomized groups contained ten questions
each. Each reader had instructions to use only the matching file per question.
File access was neither enforced nor logged, so cross-question influence is
possible. Retrieval and prompts were developed on this split.

One saved answer per item was fixed before grading. The original
`evaluate_qa.py` templates were rendered for each question and sent to
Claude Haiku in ten batches of 50. A `yes` grade earns one point. The full
Haiku judgment set was used throughout. An incomplete Opus check covered
350 questions and contributed no grades. Exact Claude snapshots and sampling
settings were not retained. The archive check matched all 500 rendered requests
against the original key and saved predictions.

The earlier report separated 30 unanswerable questions (30 correct).
Here each is counted once in its original `question_type`, as required for
the six-column breakdown. The total remains 492/500. No LongMemEval-M or
LongMemEval-V2 results enter this row.

## LoCoMo

On 27 December, Cortex `7b897ec951d8a68c66a66d028941b5832d398884` ran
locally on Windows with Ollama `nomic-embed-text` (768 dimensions).
[LoCoMo by Maharana et al.](https://github.com/snap-research/locomo)
is used for non-commercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The original keys were used even for flagged questions. Category 5 accounts
for all 446 questions outside this four-category result. The category mapping
is 4 single-hop, 1 multi-hop, 2 temporal and 3 open-domain.

Each conversation had its own workspace. Each session was imported as one
JSONL file with message time, speaker and text including supplied captions.
`packs.py` embedded each conversation, then queried it with the stripped
question and a 12,000-character limit. The archived `real12` path used these
steps. The final command graded the saved answers across several systems.
Only `real12` is reported here.

```bash
python packs.py practice 12000
python locomo.py run practice real12
python packs.py kept 12000
python locomo.py run kept real12,i30,z12
python.exe -X utf8 openai_mark.py
```

The native lookup in `packs.py` used the following flags.

```bash
"$LOCOMO_CORTEX" --json object context-pack --workspace-id "$workspace" \
  --query "$question" --session-rank --semantic --compact --max-context-chars 12000
```

The reader (`claude-opus-5-6`, low effort) received one question with its
retrieved notes. The `ASK` prompt requested short answers with speaker
attribution, calendar reasoning and collection of all matching facts.
The text after the last `ANSWER:` marker was retained. `openai_mark.py`
used `gpt-4o-mini-2024-07-18` at temperature 0, JSON object mode and up to
300 output tokens. The judge received `SYSTEM` and the `judge.txt` template
filled with the question, original answer and reader response. A pass required
`CORRECT` after the last `LABEL` with neither `WRONG` nor `INCORRECT`.

The same configuration covered 765 practice questions (732 correct) and 775
reserved questions (750 correct). Both groups share the same ten conversations.
The reserved group reused the indexed conversations. The reader used up to
16 workers and GPT-4o mini regraded the saved answers with up to 12 workers.
Other approaches were explored on the public data. Completed IDs were reused
on restart. The reported row uses all saved `real12` predictions and all
GPT-4o mini grades, without choosing between readers or judges per question.
On the same predictions, a separate Sonnet grade gave 1,474/1,540 and a
stricter Opus rubric gave 1,392/1,540. Neither is pooled into this score.

The 1,540 saved reader records contain 8,144,773 input tokens in total
(3,080 uncached, 8,082,785 cache writes and 58,908 cache reads). This is
usage reported by the Claude Code wrapper. The number of underlying calls
and retries cannot be independently verified.
