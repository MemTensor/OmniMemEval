# Cortex

The `cortex` adapter runs [Cortex](https://github.com/0ryant/cortex-releases), a local memory program by
Algol Ltd, through its ordinary command line, with one private store per harness user. Cortex keeps
messages as they were said. It calls no generative model to store or to search. Its licence is AGPL-3.0-or-later;
the matching source archive is not part of the benchmark download.

**In every reported run Claude Opus 5.6 then reads what Cortex found.** It sees the question and Cortex's
extracts, may ask Cortex for up to three more searches once, and writes either notes for the answer model or
the answer itself. This is a generative step at search time, with its own instructions. Read the rows with
that in mind; they are not directly comparable with rows that use only the recommended models.

| Benchmark | What Claude writes | Who answers |
| --- | --- | --- |
| BEAM 100K, BEAM 10M | notes, which can contain a likely answer | `gpt-4.1-mini-2025-04-14`, standard prompt |
| PersonaMem v2 | short notes on what fits this user; Claude never sees the options | `gpt-4.1-mini-2025-04-14`, standard prompt |
| LoCoMo, LongMemEval-S, HaluMem | the answer | Claude; the answer stage passes it on (`reflect_answer`) |

`gpt-4o-mini-2024-07-18` judged every run with the standard prompts, once per question. PersonaMem v2 uses option matching.

## How it answers the harness

- `add(messages, user_id, session_key)`: one session becomes two documents in the user's store, the user's own
  messages and the assistant's replies, each line with its date, role, message number and text. A session that is
  stored already is not stored again. Texts too long for Cortex (65,536 bytes) or for the embedding model are
  stored in parts, and sessions of BEAM 10M in documents of 200 messages (Cortex takes files of up to 4 MiB).
- LoCoMo: one store per conversation, each session once. Both people count as speakers, with their names and the
  supplied photo captions in the text.
- `search(query, user_id, question_date)`: `cortex object context-pack --session-rank --compact` once for each of
  the two sides, with meaning search (`nomic-embed-text` on a local Ollama) on the user's side. The sizes are in
  characters and set per benchmark; the harness's `top_k` is not used. LongMemEval passes the question's date.
- Claude Code runs as `claude -p --safe-mode --tools "" --no-session-persistence` with the instructions in
  [`cortex_briefer.py`](../../scripts/client_factory/cortex_briefer.py). It gets no expected answer, rubric,
  category, question ID or answer option.
- `delete(user_id)`: removes that user's folder and nothing else.

## Running

1. Download the [Cortex benchmark build](https://github.com/0ryant/cortex-releases/releases/tag/cortex-0.9.3-benchmark), Ollama with
   `ollama pull nomic-embed-text`, and Claude Code, signed in. For Cortex alone leave `CORTEX_BRIEFER` empty.
2. Copy the template, fill in the paths and keys, and keep the settings block of one benchmark:

```bash
cp env_examples/.env.cortex .env.cortex
./scripts/run_beam_eval.sh --lib cortex --env .env.cortex --scale 100k --workers 4 --allow-empty-search 0 --version my_run
./scripts/run_beam_eval.sh --lib cortex --env .env.cortex --scale 10m --workers 4 --allow-empty-search 0 --version my_run
./scripts/run_locomo_eval.sh --lib cortex --env .env.cortex --workers 8 --allow-empty-search 0 --version my_run
./scripts/run_lme_eval.sh --lib cortex --env .env.cortex --workers 10 --allow-empty-search 0 --version my_run
./scripts/run_halumem_eval.sh --lib cortex --env .env.cortex --workers 10 --allow-empty-search 0 --version my_run
./scripts/run_pmv2_eval.sh --lib cortex --env .env.cortex --workers 10 --allow-empty-search 0 --version my_run
```

Use a new, empty `CORTEX_WORK_DIR` and a new `--version` for each run. The stores hold the benchmark chats in
plain text; never point the folder at your own Cortex data. Claude's wording differs from run to run, so a
rerun repeats the method, not each answer.

The offline tests are in `scripts/tests/unit/test_cortex_client.py`; stand-in programs play Cortex and Claude Code.

## Result provenance

One run per benchmark by Ryan Tilcock (Algol Ltd), 29 and 30 December 2026, on harness `db952ef` plus this
adapter; no pipeline, prompt or metric changes. OpenAI's dated models were called directly, one judgment per
question. The settings and the one run to be entered were written down before any question of that run was
searched. No question failed, was skipped or was marked again.

| Benchmark | Questions | Score | 95% range | Best practice score before the run | Search, average (95th percentile) | Second look | Version |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| BEAM 100K | 400 | 84.64 ± 28.10 | 81.69 to 87.41 (questions) | 82.23 on other data | 12.9 s (26.1 s) | 105 | `full-v093claude` |
| BEAM 10M | 200 | 75.28 ± 36.31 | 70.83 to 80.07 (conversations) | 80.89 on other data | 21.1 s (38.5 s) | 135 | `ten-big3` |
| LoCoMo | 1,540 | 97.34 (1,499) | 96.49 to 98.12 (questions) | 98.28 | 6.1 s (14.6 s) | 128 | `locomo-full-lofinal2` |
| LongMemEval-S | 500 | 99.60 (498) | - | 98.18 | 71.9 s (108.8 s) | 40 | `lme-full-lmfinal2` |
| HaluMem Medium | 3,467 | 90.25 (3,129) | 89.15 to 91.36 (people) | 90.83 | 6.3 s (8.2 s) | 434 | `hm-full-hmfinal` |
| PersonaMem v2 | 5,000 | 67.72 (3,386) | 66.52 to 68.90 (people) | 66.38 | 13.4 s (35.5 s) | 1,144 | `pm-full-pmfinal` |

Search times hold Cortex and Claude, with 8 to 12 questions at once on one PC and sometimes several benchmarks at
once. LongMemEval-S also holds making each history's vectors, before its only question.

| Item | Value |
| --- | --- |
| Cortex | 0.9.3, built from commit `55393148`; Windows program SHA-256 `0d4be97b37b48c6aea87580e2ea731e33537eef2f44555febc693d17f3a37876`; public download: [benchmark build](https://github.com/0ryant/cortex-releases/releases/tag/cortex-0.9.3-benchmark), Windows and Linux, unsigned. It is not the 0.9.3 product release |
| Reader of the extracts | `claude-opus-5-6` through Claude Code, a Claude subscription, `--effort medium`; every call reported this model |
| Embeddings | `nomic-embed-text`, local Ollama |
| Datasets | BEAM 100K `613b85b9…`, BEAM 10M `77532f4e…`, LoCoMo `79fa87e9…`, LongMemEval-S `d6f21ea9…`, HaluMem Medium `486fbc13…`, PersonaMem v2 `benchmark.csv` `95f2a8a3…`; answer keys unmodified |
| Answer prompt tokens | BEAM 100K 375,856 in 400 calls (940 each); BEAM 10M 201,993 in 200 calls (1,010 each); PersonaMem v2 4,133,828 in 5,000 calls (827 each); none where Claude answers. Claude reads up to 200,000 characters of extracts per question; its tokens were not recorded |
| Cost | OpenAI about 0.66 USD (BEAM 100K), 0.35 (BEAM 10M), 1.70 (PersonaMem v2), under 0.30 each for the others; Claude's subscription use is not included |
| Records | [`cortex_runs`](./cortex_runs/README.md): one line per question, every final answer with what the judge returned for it, and a verifier |
| Judge-only replay | On 31 December 2026 the LoCoMo, LongMemEval-S and HaluMem answers were marked a second time to record the judge's literal replies: 5,493 of 5,507 labels are the same as in the first marking (HaluMem 3,453 of 3,467). The scores above are those of the first marking; the [replay](./cortex_runs/README.md#judge-only-replay) is not used for any row |

### Disclosures

- **Public questions informed the work.** LongMemEval-S (all 500 questions) and LoCoMo (all ten conversations) were
  used while Cortex was developed. The LongMemEval-S and LoCoMo scores are scores on familiar questions.
- **Practice for these runs.** BEAM: 500K and 1M conversations only, which share no user message with the reported
  sets. LoCoMo: conversations 2 and 3. LongMemEval-S: 55 questions. HaluMem: 2 of 20 people. PersonaMem v2: 10 of 200
  people. The last four are parts of the reported sets; without them the scores are 97.40 (LoCoMo), 90.31 (HaluMem) and 67.81
  (PersonaMem v2). For PersonaMem v2 the instructions were written after reading misses of those 10 people, which
  raised their score from 47.23 to 66.38.
- **Direct answers were chosen on practice.** LoCoMo 98.28 against 96.57 with notes, HaluMem 90.83 against 87.78,
  LongMemEval-S 98.18 both ways. On BEAM practice notes were better in all three comparisons (by 1.3 to 1.8 points).
- **Runs that were stopped.** A first store of BEAM 10M, LoCoMo and LongMemEval-S was abandoned while storing, before any
  search (messages too long for the embedding model; two storing programs at once), and started again empty.
- **BEAM 100K.** The same questions and settings with Cortex 0.9.2 were searched but never answered or marked, because
  0.9.3 became the version to report. The evidence of both versions is the same for all 400 questions with the plain settings.
- **Cortex without Claude.** BEAM 100K: 75.72 ± 33.08 with 24,000 + 8,000 characters and the standard answer model (7,379 context
  tokens; searched with 0.9.2, same evidence as 0.9.3). An earlier adapter with word search only, 28 December 2026, scored 81.04 on LoCoMo and
  84.20 on LongMemEval-S with the standard models. There is no such run for BEAM 10M, HaluMem or PersonaMem v2.
- The adapter gained options between the runs; its instructions for a benchmark did not change after that run began.
- Claude has no fixed temperature here, and it may know public benchmark texts from training. That was not measured.
- LoCoMo and HaluMem are licensed for non-commercial use; these scores are published as research results.
