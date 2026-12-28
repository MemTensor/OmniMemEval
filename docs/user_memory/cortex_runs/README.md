# Cortex contributor run

Algol ran the [Cortex CLI adapter](../cortex.md#result-provenance) locally
on Linux under WSL. The retrievals were frozen on 28 December 2026.
OpenAI calls were recorded on 2026-12-28 UTC.
These public questions were used during development. Performance on new
tasks may differ. Archive-based Claude scores came from separate experiments
and supply no predictions or grades for these rows.

## Run identity

- Cortex 0.9.3, pending [public availability](https://github.com/0ryant/cortex-releases/releases). Run build
  `55393148d0316c31aa7eaa4dd70ff683dadbc9f3`. The exact Linux executable
  SHA-256 appears in [summary.json](./summary.json).
- [OmniMemEval base](https://github.com/MemTensor/OmniMemEval/tree/f3d8d35cfce8aead40e028eaea243f0fc25a162a)
  plus the [Cortex adapter](https://github.com/0ryant/OmniMemEval/tree/3ecd8f87c4fdb19b666eab571183ba2cefaa3430).
  The summary identifies the adapter, prompt and stage files by SHA-256.
- Python 3.12, [retrieval packages](./retrieval-versions.txt) and
  [answer and grading packages](./scoring-versions.txt). The CLI and
  local stores handled writing and reading memory with no model calls.
- [Setup and commands](../cortex.md), [credential-free template](../../../env_examples/.env.cortex).
  One independent run per benchmark, using version `native_s2` or `native_l2`.
  Each stage used the preceding stage's checkpoints. Reader and judge used
  the standard temperature of zero and no added output limit.

The first LongMemEval-S ingestion stopped when two sessions contained an
embedded byte order mark. The adapter now escapes that character in JSON,
preserving the decoded text. Both datasets started again in fresh directories.
The two LoCoMo retrievals agreed on all rendered contexts. No answer or
judge calls were made for the earlier retrieval attempts.

The reported context comes from the top 20 available passages by native
session rank inside a 36,000-character pack. The adapter validates the
citations locally and presents the passages in pack order. The reader
generated its answer from these passages. The local operator inspected
retrieval coverage and explored other passage limits before scoring.
Only the original 20-passage inputs were sent for the reported comparison.

## Coverage and scoring

The dataset files and answer keys are unmodified. See [dataset sources and
licenses](../../../THIRD_PARTY_NOTICES.md). One Boolean judgment per question
enters the score. All in-scope questions have a final answer and judgment.
The denominator includes both passes and misses. Divide correct by total and
multiply by 100, rounding at the end. The judge uses the repository's
`JUDGE_SYSTEM_PROMPT` and `JUDGE_PROMPT` rubric, which permits semantically
matching responses. These are LLM judgments. No exact-match criterion was
added.

- [LongMemEval-S](./lme.jsonl) covers all 500 cleaned questions in file
  order with the original question IDs and six types. The 30 abstentions
  remain in their original types. The reader used `LME_ANSWER_PROMPT`.
- [LoCoMo](./locomo.jsonl) covers 1,540 non-adversarial questions in ten
  conversations. Category 5 accounts for the 446 out-of-scope items.
  Each ID uses `sample_id:qa_index` with the zero-based index in the
  unfiltered QA list. Categories 4, 1, 2 and 3 denote single-hop, multi-hop,
  temporal and open-domain questions. The reader used `LOCOMO_ANSWER_PROMPT`
  after the standard response stage merged identical speaker sections.
  Eleven question pairs in one conversation share the same text, context,
  key and category. The upstream answer checkpoint indexes by question
  text within the conversation. Both positions therefore use the last saved
  response to that text. Both original positions remain in the denominator.
  API accounting includes repeated requests. LoCoMo by Maharana et al.
  is used for non-commercial research under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Usage

The provider-side model snapshots in the completed calls matched the requested
`gpt-4.1-mini-2025-04-14` and `gpt-4o-mini-2024-07-18`. The metering gateway
accepted only the selected models, recorded usage, and enforced a shared
USD 20 upper bound. The gateway observed each attempt. Cost is calculated
from reported tokens at the following USD rates per million. Standard input,
cached input and output cost 0.40, 0.10 and 1.60 for
[the reader](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
and 0.15, 0.075 and 0.60 for
[the judge](https://developers.openai.com/api/docs/models/gpt-4o-mini).
The upper column includes conservative reservations where billing was
uncertain. These are token-based estimates, excluding local compute,
provider credits and taxes.

| Set | Stage | Attempts | Completed | Failed attempts | Timeouts | Input | Cached subset | Output | USD | Upper USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S | answer | 500 | 500 | 0 | 0 | 2,855,184 | 0 | 55,360 | 1.230650 | 1.230650 |
| LongMemEval-S | judge | 500 | 500 | 0 | 0 | 275,673 | 0 | 3,000 | 0.043151 | 0.043151 |
| LoCoMo | answer | 1,540 | 1,540 | 0 | 0 | 2,499,635 | 8,192 | 39,495 | 1.060588 | 1.060588 |
| LoCoMo | judge | 1,540 | 1,540 | 0 | 0 | 701,070 | 0 | 9,240 | 0.110704 | 0.110704 |

The Context Tokens column uses total provider-reported reader input divided
by evaluated questions, including the whole prompt and cached tokens.
This follows the final answer-stage usage report. The intermediate
NLP metric counts only the retrieved context. The detailed table rounds
to the nearest token. It omits this entry if
there are more completed reader calls than evaluated questions. The costs
still include all observed calls. The combined upper bound and cost fields
in the summary use billionths of one US dollar.

## Verification

From the repository root, check the record digests and recompute scores and
usage arithmetic. Supplying the datasets also verifies the exact file hashes
and the ID and category of every record in order.

```bash
python docs/user_memory/cortex_runs/verify.py
python docs/user_memory/cortex_runs/verify.py --data-dir data
```

Before preparing these files, the contributor matched the saved reader inputs
to the frozen contexts and checked each stage's request digests with
multiplicity against the gateway ledger. The runner and gateway agree on
answer calls and tokens. The verifier checks coverage and score arithmetic.
The public files omit source text, model inputs and outputs,
credentials, endpoints and provider request IDs. Regrading requires original
predictions or a fresh run. The local gateway and private call ledger
are outside this package.
