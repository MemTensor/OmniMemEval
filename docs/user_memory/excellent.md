# Excellent

The `excellent` adapter evaluates Excellent's memory engine (the feature the
Excellent app calls Recall) by running it as a local command-line program.
Excellent is not open source. The engine runs on macOS on Apple silicon.

## Deployment and configuration

| Setting | Value |
| --- | --- |
| Backend | Excellent 1.9.3, local, one private engine home and index per evaluation user |
| Engine | `Excellent.app/Contents/MacOS/excellent-engine` from the public DMG (below), signed (Team ID X3P47YKV7W); `excellent-engine version` reports `1.9.3` |
| Ingest | Each `add` writes one session as one session log and indexes it before returning; messages keep their `chat_time` (messages sharing a time are spaced 1 ms apart to keep their order) |
| Search | `excellent-engine recall context` with the question verbatim, `--scope all`, `--as-of` one day after the newest stored message (`EXCELLENT_AS_OF=last+1d`). It returns one reading packet: whole past sessions, dated and in time order, cut to a token budget (default 25,000; `EXCELLENT_BUDGET` sets it). The harness's `top_k` is not used |
| LoCoMo store layout | One store per conversation: each session once, under the speaker A user ID, searched once per question (`shared_conv_search`) |
| Memory service model | none (the engine calls no generative or embedding model to store or search) |

## Running

Install Excellent, or mount the DMG and point `EXCELLENT_ENGINE` at the
engine inside it:

```bash
cp env_examples/.env.excellent .env.excellent   # fill ANSWER_* and EVAL_* credentials
./scripts/run_beam_eval.sh --lib excellent --env .env.excellent --workers 2 --scale 100k --version my_run
./scripts/run_beam_eval.sh --lib excellent --env .env.excellent --workers 2 --scale 10m --version my_run
```

The offline adapter tests are `scripts/tests/unit/test_excellent_client.py`;
a stand-in program plays the engine, so they need no Mac.

## Result provenance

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
