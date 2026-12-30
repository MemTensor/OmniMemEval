# Records of the Cortex runs

One line per question for each run in [Cortex: result provenance](../cortex.md#result-provenance): the question's ID in
the dataset, its type, its score, how long search and answer took, and the first 16 characters of the SHA-256 of the
answer. The files hold no question, chat, reference or answer text. BEAM lines also hold the mark of each rubric
item; event ordering has one score per question. `summary.json` holds the totals.

```bash
python docs/user_memory/cortex_runs/verify.py
```

IDs: BEAM `conversation:question index`; LoCoMo `sample_id:index in the unfiltered qa list` (category 5 is out of scope);
LongMemEval-S `question_id`; HaluMem `user__session__question`; PersonaMem v2 the row number in `benchmark.csv`.
