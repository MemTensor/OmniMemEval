# Excellent

The `excellent` adapter evaluates Excellent's memory engine (the feature the
Excellent app calls Recall) by running it as a local command-line program.
Excellent is not open source. The engine runs on macOS on Apple silicon.

## Deployment and configuration

| Setting | Value |
| --- | --- |
| Backend | Excellent 1.17.9, local, one private engine home and index per evaluation user |
| Engine | `Excellent.app/Contents/MacOS/excellent-engine` from the public DMG (below), signed (Team ID X3P47YKV7W); `excellent-engine version` reports `1.17.9` |
| Rule learning | Off: `EXCELLENT_RULE_LEARNING=off`, already set in `env_examples/.env.excellent`. The adapter runs `excellent-engine recall feed self off` in each evaluation user's new store, after any cleanup and before its first ingest. By default 1.17.9 also saves rules it infers from a person's sessions as short lessons in the same index, which can change a packet |
| Ingest | Each `add` writes one session as one session log and indexes it before returning; messages keep their `chat_time` (messages sharing a time are spaced 1 ms apart to keep their order) |
| Search | `excellent-engine recall context` with the question verbatim, `--scope all`, `--as-of` one day after the newest stored message (`EXCELLENT_AS_OF=last+1d`). It returns one reading packet: whole past sessions, dated and in time order, cut to a token budget (default 25,000; `EXCELLENT_BUDGET` sets it). The harness's `top_k` is not used |
| LoCoMo store layout | One store per conversation: each session once, under the speaker A user ID, searched once per question (`shared_conv_search`) |
| Memory service model | none (the engine calls no generative or embedding model to store or search) |

## Running

Install Excellent, or mount the DMG and point `EXCELLENT_ENGINE` at the
engine inside it:

```bash
cp env_examples/.env.excellent .env.excellent   # fill ANSWER_* and EVAL_* credentials; rule learning is off in this file
./scripts/run_beam_eval.sh --lib excellent --env .env.excellent --workers 2 --scale 100k --version my_run --clear 1
./scripts/run_beam_eval.sh --lib excellent --env .env.excellent --workers 2 --scale 10m --version my_run --clear 1
./scripts/run_lme_eval.sh --lib excellent --env .env.excellent --workers 2 --version my_run --clear 1
```

These commands build the configuration in the results below. To run the engine's
default instead, with rule learning on, remove `EXCELLENT_RULE_LEARNING` from the
env file. A store keeps the setting it was built with, and adding to it under
another setting is an error.

Checked 2026-12-31 through `run_beam_eval.sh` on empty stores, with the engine
from the public 1.17.9 DMG and no model calls (`--scale 100k --to-step 2`).
Packets identical to the scored BEAM 100K run:

| Setup | Identical |
| --- | ---: |
| `EXCELLENT_RULE_LEARNING=off`, `--clear 1` | 400 of 400 |
| `EXCELLENT_RULE_LEARNING=off`, `--streaming 1 --restart-unit 1` | 400 of 400 |
| Unset (engine default), `--clear 1` | 343 of 400 |

The offline adapter tests are `scripts/tests/unit/test_excellent_client.py`;
a stand-in program plays the engine, so they need no Mac.

## Result provenance

Run on 2026-12-25 by the Excellent team, one run per part, pre-registered.
It replaces the 1.9.3 run of 2026-12-13, which is kept [below](#earlier-run-excellent-193-2026-12-13).
`gpt-4.1-mini-2025-04-14` answered and `gpt-4o-mini-2024-07-18` judged through
the direct OpenAI API, with the harness's own prompts and metrics and one judge
run. Every question was searched, answered and judged: 0 failed, 0 skipped. No
part was rerun, resumed or re-judged.

| Part | Questions | Score | 95% bootstrap CI | Context tokens per question | 1.9.3 |
| --- | ---: | ---: | --- | ---: | ---: |
| BEAM 100K | 400 | 76.26 ± 33.64 | 73.88 to 78.61 | 20,329 | 75.88 |
| BEAM 10M | 200 | 68.99 ± 37.34 | 65.82 to 72.31 | 25,129 | 62.87 |
| LongMemEval-S | 500 | 86.00 (430 / 500) | 82.80 to 89.00 | 25,194 | 83.80 |

± is the per-question SD. Intervals use 10,000 resamples, over conversations
for BEAM and over questions for LongMemEval-S. Against 1.9.3 on the same
questions, BEAM 10M gains 6.12 (95% CI 3.21 to 9.17). BEAM 100K (+0.37) and
LongMemEval-S (+2.20) have intervals that include zero.

What changed in the engine: it now fills each packet up to its token budget
with the next-ranked sessions, where 1.9.3 stopped short.

| Item | Value |
| --- | --- |
| Scored build | Commit `db75c20b469f7e96f3e333af25b6dc88fe141b6f`, engine SHA-256 `ff693442ff17a693a12b72effbf5d8390bc6495fec4339588862c9080efef850`, engine defaults. It is an untagged build from before 1.17.9, so its `version` prints the crate version, `1.0.7` |
| Public build | Excellent 1.17.9, DMG `https://excellent-downloads.nyc3.cdn.digitaloceanspaces.com/mac/Excellent-1.17.9.dmg`, SHA-256 `7974dc2243eb09f243bf4fc31764c2c02e90b422aaa385197b5e97b14008c50c`; engine SHA-256 `9da723fa7f6abd034ce3c07f09c3136fb35278854d8d82f9f1e8076a5c28fe2b` |
| Same packets | 1,700 of 1,700 packets from 1.17.9 with rule learning off are identical to the scored ones, over all five parts, checked 2026-12-30 with no model calls. With 1.17.9's default settings some packets differ (see [Running](#running)), so these scores are for rule learning off |
| Harness | OmniMemEval `f231d8c` plus this adapter at [`bce29441`](https://github.com/excellent-so/OmniMemEval/commit/bce29441920a2711d321c9136f704efc176a0e5d), which adds optional settings that this run left off; `--workers 2 --llm-workers 10` |
| Datasets | The same files as the 1.9.3 run (SHA-256s below); `longmemeval_s_cleaned.json` SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. Answer keys unmodified |
| Pre-registration | `PREREG-FULLRUN.md`, SHA-256 `c48e23f80306a006329ebf7a1f84317ee3b9b7fd34835928aae254cee1843d34`, fixed before the first answer or judge call |
| Records | https://github.com/excellent-so/omnimemeval-results/releases/tag/fullrun-20261225: search packets, answers, judgments, grades, token use, configuration and the analysis script |

### 8,000-token budget

Pre-registered beside the default: `EXCELLENT_BUDGET=8000`, otherwise the same.

| Scale | Score | 95% bootstrap CI | Context tokens per question | 1.9.3 at 8,000 |
| --- | ---: | --- | ---: | ---: |
| 100K | 77.95 | 74.93 to 80.76 | 8,065 | 74.60 |
| 10M | 67.50 | 64.41 to 71.10 | 8,132 | 59.64 |

### Held-out questions

- Retrieval was developed with conversations and practice questions from these
  same BEAM sets. Twelve conversations have been held out since 2026-12-10
  (10M: 1, 6, 9, 10; 100K: 4, 5, 9, 12, 13, 16, 18, 20). On them, BEAM 10M
  scores 69.60 (n=80), up 4.25 from 1.9.3 (95% CI 2.09 to 7.09), and BEAM 100K
  scores 77.61 (n=160), up 1.42 (95% CI -3.28 to 6.02).
- LongMemEval-S ranking was developed on 399 of the 500 questions. The other
  101 were used for the first time in this run and are scored inside the 500,
  so 86.00 is not a held-out estimate.
- The engine is closed source and this build runs on macOS on Apple silicon.

## Earlier run: Excellent 1.9.3 (2026-12-13)

Run on Excellent 1.9.3 on 2026-12-13 by the Excellent team, harness `f231d8c`
plus this adapter (no pipeline, prompt or metric changes),
`gpt-4.1-mini-2025-04-14` answering and `gpt-4o-mini-2024-07-18` judging
through the direct OpenAI API, one judge run each. The runs used this adapter
under its earlier name `recall` (settings `RECALL_*` in place of
`EXCELLENT_*`); the code is otherwise the same, and the renamed adapter
returns the same reading packets.

The archived configurations identify the public run-side harness commit
[`e31eb1a6`](https://github.com/excellent-so/OmniMemEval/commit/e31eb1a6d4e64e9c9cc54b2f28d652b8176dd72c).
Its [patch against `f231d8c`](https://github.com/excellent-so/OmniMemEval/compare/f231d8c815a165b8be730cc11976e3c9b08710f2...e31eb1a6d4e64e9c9cc54b2f28d652b8176dd72c)
adds the `recall` adapter and makes each session searchable before `add` returns.

The run was pre-registered before the first answer or judge call: both arms,
both scales, a held-out breakdown and the intervals were fixed in advance.
Records, the pre-registration and the analysis:
https://github.com/excellent-so/omnimemeval-results (release
[`beam-20261213`](https://github.com/excellent-so/omnimemeval-results/releases/tag/beam-20261213)).

| Item | Value |
| --- | --- |
| Engine | Public DMG `https://excellent-downloads.nyc3.cdn.digitaloceanspaces.com/mac/Excellent-1.9.3.dmg`, SHA-256 `4f7c35295b38e92bb25bf3d15622a5c8db2a099ccc3d593042ac53ec73b9c986`; engine SHA-256 `f3a63b9d5dbcbae97e48b3ff4682a262f86ecee11fd2ec0590ad30acc0cc85f3`; engine defaults |
| Datasets | BEAM 100K from `Mohammadta/BEAM` revision `3205395e`, `beam_100k.json` SHA-256 `613b85b9e5eca98b88de25bedb7490f1dbf61ae4c361d544452feea19bfa18a3`; BEAM 10M from `Mohammadta/BEAM-10M` revision `9b209619`, `beam_10m_10m.json` SHA-256 `77532f4ec545f5b30ff39c235dc1829ead4ae628e6e14b1cb91f1f4dfe11f99f`; answer keys unmodified |
| Commands | `run_beam_eval.sh --lib recall --env .env.recall --scale <100k\|10m> --version <name> --workers 2 --llm-workers 10`, in two invocations per scale: steps 1 to 2 with `--clear 1`, then steps 3 to 6 with `--from-step 3`. Each scale ran once; nothing was rerun or re-judged |

### BEAM 100K

| Item | Value |
| --- | --- |
| Coverage | 400 of 400 questions searched, answered and judged; 0 failed, 0 skipped; denominator 400 |
| Score | Nugget score 75.88 ± 33.82 (per-question SD); 95% bootstrap CI over conversations 72.84 to 78.81 |
| Context tokens | 8,948,750 answer prompt tokens over 400 calls (22,372 per question); 233,034 completion tokens |
| Version | `recall_v193_beam100k` |

### BEAM 10M

| Item | Value |
| --- | --- |
| Coverage | 200 of 200 questions searched, answered and judged; 0 failed, 0 skipped; denominator 200 |
| Score | Nugget score 62.87 ± 39.23 (per-question SD); 95% bootstrap CI over conversations 58.29 to 67.63 |
| Context tokens | 5,027,464 answer prompt tokens over 200 calls (25,137 per question); 116,007 completion tokens |
| Version | `recall_v193_beam10m` |

### Secondary arm: 8,000-token budget

Pre-registered beside the default, for a reading size close to other entries:
`EXCELLENT_BUDGET=8000` (then `RECALL_BUDGET=8000`), otherwise the same.

| Scale | Score | Context tokens per question | Version |
| --- | --- | ---: | --- |
| 100K | 74.60 ± 33.63 (CI 71.44 to 77.47) | 8,123 | `recall_v193_b8k_beam100k` |
| 10M | 59.64 ± 39.27 (CI 55.14 to 64.37) | 8,138 | `recall_v193_b8k_beam10m` |

### BEAM 1M

Pre-registered separately, before any answer or judge call
([`PREREG-NEXT-193.md`](https://github.com/excellent-so/omnimemeval-results/blob/main/PREREG-NEXT-193.md)).
The BEAM table has no 1M column, so this result is reported here only.
Records: release
[`beam1m-lme-20261213`](https://github.com/excellent-so/omnimemeval-results/releases/tag/beam1m-lme-20261213).

| Item | Value |
| --- | --- |
| Dataset | BEAM 1M from `prepare_beam.py --scale 1m`: 35 conversations, 700 questions; never used in development |
| Coverage | 700 of 700 questions searched, answered and judged; 0 failed, 0 skipped |
| Score | Nugget score 74.86 ± 31.21; 95% bootstrap CI over conversations 72.84 to 76.89 |
| Context tokens | 17,585,382 answer prompt tokens over 700 calls (25,122 per question) |
| Version | `excellent_v193_beam1m` |

### LongMemEval-S

| Item | Value |
| --- | --- |
| Dataset | `longmemeval_s_cleaned.json` from `prepare_longmemeval.py`, 500 questions |
| Coverage | 500 of 500 questions searched, answered and judged; 0 failed, 0 skipped; denominator 500 |
| Score | 83.80 (419 / 500); 95% bootstrap CI 80.40 to 87.00 |
| Context tokens | 12,623,675 answer prompt tokens over 500 calls (25,247 per question) |
| Command | `run_lme_eval.sh --lib recall --env .env.recall --version excellent_v193_lme --workers 2`: steps 1 to 2, then `--from-step 3` |
| Resume | The judge step crashed at start because the run environment lacked the harness's NLP-metric packages (`transformers` and others in `requirements_user_memory.txt`); they were installed and the run resumed with `--from-step 4`. All 500 answers were already saved and unchanged |
| Version | `excellent_v193_lme` |

### Disclosures

- Excellent 1.9.3's retrieval was developed with BEAM conversations from these
  same 100K and 10M sets (2026-12-10 to 2026-12-12), graded privately by a
  different model family. Twelve conversations were held out from tuning from
  2026-12-10 (10M: 1, 6, 9, 10; 100K: 4, 5, 9, 12, 13, 16, 18, 20); scores on
  them are reported separately in the records (100K held out 76.19, n=160;
  10M held out 65.35, n=80). Code rules forbade question text, ids, names,
  dates or topics; changes that fit only one data set were reverted before
  release.
- Ranking was developed on LongMemEval-S (399 of its 500 questions; the
  result above covers all 500) and, in earlier cycles, on LoCoMo. LoCoMo was
  not run for this submission.
- An earlier pre-registered run on 1.8.4 stopped after 41 of 400 answers with
  no judge call, so no score was seen; it is superseded.
- Closed source, macOS on Apple silicon only: reproducing needs a Mac and the
  public DMG.
