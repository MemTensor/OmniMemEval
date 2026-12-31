# Records of the Cortex runs

One line per question for each run in [Cortex: result provenance](../cortex.md#result-provenance): the question's ID in
the dataset, its type, its score, how long search and answer took, and the first 16 characters of the SHA-256 of the
answer. These files hold no question, chat, reference or answer text. BEAM lines also hold the mark of each rubric
item; event ordering has one score per question. `summary.json` holds the totals.

## Answers and judge outputs

[`answers/`](./answers) has one file per run with the same questions in the same order. Each line has the ID, the score,
the final answer as it was marked, and what the judge returned for it:

- **BEAM:** for each rubric item, the judge's score and its reason. Items are numbered in the order of the dataset's
  rubric. For event ordering: the position the judge found for each reference event (`-1`: not in the answer) and the
  harness's line with tau-b and coverage. The harness computes that score from the positions, and so does the verifier.
- **LoCoMo, LongMemEval-S, HaluMem:** the judge's label. The judge prompt asks for the label alone, and the harness keeps
  the label, not the text of the reply. Our usage log shows 6 output tokens for every judge call of these three runs,
  which is the length of the label object alone. The literal replies of a second marking are in the judge-only replay below.
- **PersonaMem v2:** there is no judge. `predicted` is the answer model's choice and `reference` the dataset's.

The verifier checks every answer against the hash in the first record files, which have not changed since they were
first published here, and recomputes every score from the judge output or the two choices.

## Judge-only replay

On 31 December 2026 the answers of the LoCoMo, LongMemEval-S and HaluMem runs were marked a second time, to record
the judge's literal replies. [`judge_replay/`](./judge_replay) has one line per question: the label of the first
marking, the label of the replay, and the reply with its model, system fingerprint, token counts and a hash of the request. The
replay called the harness's own judge function, with the same prompt, `gpt-4o-mini-2024-07-18` and temperature 0, on
the frozen answers. Nothing was searched or answered again.

**The reported scores are those of the first marking. The replay is not used for any row.**

| Run | Questions | Same label as the first marking | Correct, first marking | Correct, replay |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo | 1,540 | 1,540 | 1,499 | 1,499 |
| LongMemEval-S | 500 | 500 | 498 | 498 |
| HaluMem Medium | 3,467 | 3,453 | 3,129 | 3,133 |

Every one of the 5,507 replies is the label object alone, 6 output tokens. In HaluMem 14 labels differ: 9 answers marked
wrong the first time were marked correct in the replay, and 5 the other way. BEAM was not replayed: its records hold
the judge's score and reason for every rubric item. PersonaMem v2 has no judge. The verifier checks the replay files
against the first labels and reports the agreement; it does not use them for a score.

The answers and the judge's reasons quote or restate benchmark material. They are published so that these results
can be checked; the licence of each benchmark applies to that material.

```bash
python docs/user_memory/cortex_runs/verify.py
```

IDs: BEAM `conversation:question index`; LoCoMo `sample_id:index in the unfiltered qa list` (category 5 is out of scope);
LongMemEval-S `question_id`; HaluMem `user__session__question`; PersonaMem v2 the row number in `benchmark.csv`.
