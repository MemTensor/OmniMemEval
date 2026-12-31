# Counterparts

The `counterparts` adapter runs [Counterparts](https://www.npmjs.com/package/counterparts), a memory
layer for AI assistants, in process through a small bun bridge, with one local store per harness user.
Counterparts does not index raw turns. In normal use the assistant it serves writes the memories; here
a sealed Claude call plays that assistant. At `add`, that writer reads each session once and writes
memories (each dated, with its status and source session) through the product's own write path. Every
memory is embedded by the package's local static embedding model (`potion-base-8M`). `search` is the
product's own `recall` tool in `facts` mode, called in process with no generative model. On LongMemEval-S only, a Claude model
also reads that result and may ask `recall` again: see [Second search](#second-search-longmemeval-s).

The writer is a generative model that reads every session during the run. All four rows used
`claude-opus-5-6`, not the recommended memory-service model: see [Writer model](#writer-model). The LoCoMo and LongMemEval-S rows are also
answered by `claude-opus-5-6`; BEAM and HaluMem are answered by the standard `gpt-4.1-mini-2025-04-14`. The current rows are described in
[LoCoMo run, 2026-12-23](#locomo-run-2026-12-23), [BEAM 100K and HaluMem runs, 2026-12-23](#beam-100k-and-halumem-runs-2026-12-23) and
[LongMemEval-S run, 2026-12-28](#longmemeval-s-run-2026-12-28).
The other sections describe our earlier runs of 2026-12-10 and 12-11 unless they say otherwise.
Questions about the adapter or the runs: open an issue on the
[bridge repository](https://github.com/mlapeter/counterparts-omnimemeval/issues).

## How it answers the harness

- `add(messages, user_id, speakers=None, session_key=None, chat_time=None)`: one call is one session.
  The client passes the turns (speaker, text and, for LoCoMo, the shared photo's `blip_caption`), the
  two speakers, the session key and the session time to `bun src/bridge.ts add --dir <state>/<user>`.
  The bridge has the writer read the session and deposits what it writes. A session key already
  written is skipped, so a resumed ingestion never writes a session twice.
- `search(query, user_id, top_k)`: `bun src/bridge.ts search`. The bridge copies the user's store
  (recall keeps bookkeeping, so one search never changes the next), sets the clock to the day after the
  latest session, and calls `recall`. It returns the tool's rendered text: one numbered entry per memory
  with its dates, status and the memory itself, read 10 entries a page until `top_k` entries are in,
  followed by the titles of further matches that the tool lists.
- `delete(user_id)`: removes that user's store directory and nothing else.
- User ids name store directories. Only ids of lowercase letters, digits, `_`, `.` and `-`, starting
  with a letter or digit and not ending with `.`, are accepted (the harness puts `--version` into each user id,
  so use a lowercase `--version`), each as its own directory name. Any other id is refused before
  the bridge runs, so no two accepted ids can share a store, even on a case-insensitive filesystem.
- LoCoMo: each session is stored once, as one conversation between the two speakers, in the speaker-A
  store of its conversation, and searched with `shared_conv_search`.
- BEAM (`COUNTERPARTS_WRITER=beam`): one store per conversation. Each BEAM session (a batch of
  user/assistant turns, dated by its `time_anchor`) is one `add` under its own session key, read by the
  bridge's BEAM writer (one user with an assistant) as one day, in parts of 24,000 characters.
- HaluMem (`COUNTERPARTS_WRITER=beam`, with the person lines): one store per user. Each session is one
  `add` under its own session key and time, read by the same writer (the persona with an assistant) as one
  day, in parts of 24,000 characters.
- LongMemEval-S (`COUNTERPARTS_WRITER=lme`): one store per question. Its haystack sessions go in time order (`lme_ingestion.py` and `lme_streaming.py` sort them for this
  adapter; ties keep dataset order), each one `add` at its own date, read by BEAM's writer in one call. `search` also passes the question's date, which the
  bridge uses as the clock.
- Searches go through `counterparts_search` (`search_helpers.py`), which is `generic_text_search` plus the question's date; the client sends that date in
  LongMemEval mode only. PersonaMem v2 was not evaluated; no row is reported for it.

## Writer model

The [recommended memory-service model](./results.md#evaluation-setup) is `gpt-4.1-mini-2025-04-14`.
Counterparts has no extraction model of its own: the writer is the assistant the memory serves, in our
users' case a Claude model. The current rows (2026-12-23) used `claude-opus-5-6`; the earlier runs used `claude-opus-5-5`. Both were requested through Claude Code's
print mode (`claude -p`, signed in to a Claude subscription), sealed: no tools, no settings or hooks, no MCP
servers, no session persistence. The bridge also sets `MAX_THINKING_TOKENS=0`, but Claude Opus 5.5 does not
run with thinking disabled: a check by the run author on 2026-12-15 with the two Claude Code versions the runs used showed
`claude -p` still spending thinking tokens with that setting. So the writer ran with thinking on, at Claude
Code's default effort; the bridge neither set nor recorded effort or thinking tokens. The bridge gives the writer a
benchmark-specific instruction (LoCoMo's two friends; BEAM's and HaluMem's one user with an assistant); on
BEAM and HaluMem a second "settle" call per part links an updated fact to the one it replaces. The prompts
are in the bridge's source and pinned by SHA (under [Result provenance](#result-provenance)); the bridge
refuses to run if they no longer match. These rows are therefore not directly comparable with rows written
by the recommended model.

The bridge's `api` transport (`COUNTERPARTS_WRITER_TRANSPORT=api`, `ANTHROPIC_API_KEY`) sends the same
system prompt and message to the Anthropic Messages API, `max_tokens` 16000, with no `thinking` or effort
field (the API's defaults for the model), for anyone reproducing the runs without a Claude subscription. At
the three run tags it sent `thinking: {type: "disabled"}`, which `claude-opus-5-5` rejects; the bridge's
default branch fixes that in a commit after the tags (`95ddb0e`; branch head [`8c41690`](https://github.com/mlapeter/counterparts-omnimemeval/tree/8c4169007371cd16d2cf16b231f00b87cc760445)), and the [adapter smoke](#adapter-smoke)
passed on it with `claude-opus-5-5` on 2026-12-15. The reported runs used `claude-p`; the two transports
are not claimed to give identical writes.

## Setup

1. Install [bun](https://bun.sh) (the runs used bun 1.3.10) and, for the `claude-p` transport,
   [Claude Code](https://docs.anthropic.com/en/docs/claude-code) signed in to a Claude subscription
   (the runs used Claude Code 2.1.345, and likely 2.1.346 for the later HaluMem calls; see [Result provenance](#result-provenance)).
   The `api` transport uses `ANTHROPIC_API_KEY` instead.
2. Check out the bridge at the tag of the run you are reproducing and install its locked dependencies
   (npm `counterparts` 0.4.8):

   ```bash
   git clone https://github.com/mlapeter/counterparts-omnimemeval
   cd counterparts-omnimemeval && git checkout <tag> && bun install --frozen-lockfile
   ```

   Each tag is the bridge exactly as one reported run used it: `om17-locomo`, `om19-beam-100k`,
   `om21-halumem-medium`. Reproduce a run on its own tag. The 2026-12-23 runs have their own tags, on npm `counterparts` 0.4.12, and the
   LongMemEval-S run has `om40-longmemeval-s`, on 0.4.13.
3. For HaluMem, build the owner-names map (each user's name from the dataset's persona) with the bridge's
   script; see [Person lines](#person-lines-halumem).
4. Copy the template and fill in the bridge and store paths, uncommenting the block of the benchmark you
   run:

   ```bash
   cp env_examples/.env.counterparts .env.counterparts
   ```

The table is for the 2026-12-10 and 12-11 runs. The 2026-12-23 BEAM and HaluMem runs changed only `COUNTERPARTS_WRITER_MODEL`, to `claude-opus-5-6`.

| Setting | LoCoMo run | BEAM 100K run | HaluMem run | Default |
|---|---|---|---|---|
| `COUNTERPARTS_WRITER` | `locomo` (default) | `beam` | `beam` | `locomo` |
| `COUNTERPARTS_WRITER_MODEL` | `claude-opus-5-5` | `claude-opus-5-5` | `claude-opus-5-5` | `claude-haiku-5-5` |
| `COUNTERPARTS_WRITER_TRANSPORT` | `claude-p` | `claude-p` | `claude-p` | `claude-p` |
| `COUNTERPARTS_LIVE_WRITES` | off | `on` | `on` | off |
| `COUNTERPARTS_PERSON_LINES` | off | off | `on` | off |
| `COUNTERPARTS_OWNER_NAMES` | unset | unset | the map | unset |
| `COUNTERPARTS_KEEP_EMPTY_PAGE` | off | off | `on` | off |
| `COUNTERPARTS_TIMEOUT` | 900 | 21600 | 21600 | 900 |
| `COUNTERPARTS_REQUIRE_EXPLICIT_DIR` | unset | `1` | `1` | unset |
| `TOPK` | 20 | 20 | 20 | 20 |

`COUNTERPARTS_LIVE_WRITES=on` gives the writer two things a live Counterparts session has: a due date
(`eventDate`) on a memory of something planned, and a second writer call per part (the "settle" pass) that
sees each new memory beside its nearest stored neighbours and may mark an older memory as replaced by a
newer one through the product's own `settleContradiction`, only between memories shown together.

| Live writes | BEAM 100K, 12-10 | HaluMem, 12-11 | BEAM 100K, 12-23 | HaluMem, 12-23 |
|---|---:|---:|---:|---:|
| Parts written | 603 | 1,441 | 603 | 1,441 |
| Settle passes (failed, skipped) | 602 (0, 1) | 1,441 (0, 0) | 603 (0, 0) | 1,441 (0, 0) |
| Settles proposed / applied | 410 / 134 | 763 / 285 | 350 / 169 | 706 / 471 |
| Proposed settles refused: pair not shown together | 271 | 478 | 176 | 235 |
| Proposed settles refused by the product (`pending-date`) | 5 | 0 | 5 | 0 |
| Memories with a due date | 450 | 9 | 511 | 11 |

### Person lines (HaluMem)

HaluMem's sessions are one user talking with an assistant, and the user is a named persona. In a live
session the assistant knows whose memory it is writing, and is not told to play its own words down.
`COUNTERPARTS_PERSON_LINES=on` changes the writer prompt (pin `5771d091642d`) in three ways: the writer is
told the user's name; the benchmark sentence "The user's own facts come first" is dropped; and the line that
told it to keep what it said itself brief is replaced by one to keep what it said that mattered (a named
recommendation, a number, a time or quantity, an instruction), marked as its own, with "occasionally"
removed from the list of what to keep. These changes came from reading earlier HaluMem misses. The name
comes from a map of user id to name (`COUNTERPARTS_OWNER_NAMES`) built from the persona's `Name:`
line only; no other persona field and no question, answer or evidence is read. The bridge records the map's
SHA in each store and refuses a store written with another map. The map is not distributed (HaluMem is
CC BY-NC-ND 4.0); the bridge's `scripts/halumem-owner-names.ts` (default branch, [`8c41690`](https://github.com/mlapeter/counterparts-omnimemeval/tree/8c4169007371cd16d2cf16b231f00b87cc760445)) builds it from the
harness's `data/halumem/HaluMem-Medium.jsonl` and checks it byte for byte against the map the run read
(SHA-256 `5c8d8052a64544a3e6716c84e4224af06f3be93db1ee290d0de1381107b4e83e`); on 2026-12-15 its output was
identical. See the bridge README for the command.

`COUNTERPARTS_KEEP_EMPTY_PAGE=on`: when `recall` finds nothing in a question's time window, its page
says so in words ("nothing in that window"). With the switch on, that page is returned to the harness
instead of an empty result, as a live session would read it. On counterparts 0.4.8 such a recall already
falls back to results outside the window, so the switch rarely applies (not measured).

## Offline adapter tests

```bash
python -m unittest scripts/tests/unit/test_counterparts_client.py
```

The bridge is replaced by a small Python stand-in with the same three commands, so the tests need
neither bun nor a writer.

## Adapter smoke

With the bridge checked out (any tag for `claude-p`; the default branch for the `api` transport with
`claude-opus-5-5`), from the harness root, this writes one session for each of two
users, checks that a search of one never returns the other's memory, deletes one through the harness's
`delete_user_data` and checks the other is intact. It calls the writer (four short writer calls) but
neither the answer nor the judge model. Use a dedicated `COUNTERPARTS_STATE_DIR` under the bridge's
`runs/` or the system temp directory; its store-opening guard enforces these locations during ingestion.
Cleanup removes each user's directory under this configured root.

```bash
COUNTERPARTS_BRIDGE=<bridge> COUNTERPARTS_STATE_DIR=<bridge>/runs/smoke \
COUNTERPARTS_WRITER_MODEL=claude-opus-5-5 COUNTERPARTS_WRITER_TRANSPORT=claude-p python - <<'PY'
import sys; sys.path.insert(0, "scripts")
from client_factory.registry import create_client
from utils.streaming import delete_user_data

c = create_client("counterparts")
sp = ("Caroline", "Melanie")
c.add([{"role": "user", "name": "Caroline", "content": "Caroline: I adopted a grey cat named Pumpernickel last week."},
       {"role": "assistant", "name": "Melanie", "content": "Melanie: Aw, what a great name!"}],
      "smoke-a", speakers=sp, session_key="session_1", chat_time="2023-05-08T13:56:00+00:00")
c.add([{"role": "user", "name": "Caroline", "content": "Caroline: I'm running the Kyoto marathon this October."},
       {"role": "assistant", "name": "Melanie", "content": "Melanie: Good luck with the training!"}],
      "smoke-b", speakers=sp, session_key="session_1", chat_time="2023-07-01T07:00:00+00:00")
a = c.search("What is Caroline's cat's name?", "smoke-a", 20)
b = c.search("Where is Caroline running a marathon?", "smoke-b", 20)
assert "Pumpernickel" in a and "Kyoto" not in a
assert "Kyoto" in b and "Pumpernickel" not in b
assert delete_user_data("counterparts", c, "smoke-a") == (True, None)
assert "Kyoto" in c.search("Where is Caroline running a marathon?", "smoke-b", 20)
c.delete("smoke-b")
print("add=2 search=3 delete=2 OK")
PY
```

Run on 2026-12-11 on a fresh clone of the bridge at tag `om17-locomo` (`bun install --frozen-lockfile`,
counterparts 0.4.8, bun 1.3.10), Python 3.12.16, writer `claude-opus-5-5` via `claude -p`: it passed, and
after the first delete only `smoke-b`'s store remained.
Run again on 2026-12-15 on a fresh clone of the bridge's default branch (the same tree as
[`8c41690`](https://github.com/mlapeter/counterparts-omnimemeval/tree/8c4169007371cd16d2cf16b231f00b87cc760445)) with `COUNTERPARTS_WRITER_TRANSPORT=api` and `claude-opus-5-5`, Python 3.12.16: it
passed (its output is in the run records, `smoke/`).

## Runs

```bash
./scripts/run_locomo_eval.sh  --lib counterparts --env .env.counterparts --version my_run --workers 2 --save-model-input 1
./scripts/run_beam_eval.sh    --lib counterparts --env .env.counterparts --version my_run --scale 100k --workers 2 --save-model-input 1
./scripts/run_halumem_eval.sh --lib counterparts --env .env.counterparts --version my_run --variant medium --workers 1 --save-model-input 1
```

with the BEAM or HaluMem block of the template uncommented for those runs. LongMemEval-S is under [its own run](#longmemeval-s-run-2026-12-28). All other options were the
scripts' defaults; each run's `experiment_config.sh` is in the records.

## LoCoMo run, 2026-12-23

The LoCoMo row, **95.19 (1,466 of 1,540)**, is one full run with a fresh ingestion by Mike LaPeter (Counterparts). It replaces
our 2026-12-10 row (90.97), whose description stays below.

| | |
|---|---|
| Memory writing | `claude-opus-5-6` through `claude -p` (Claude Code 2.1.357 installed), same writer prompt as before (`82aefc278898`), at Claude Code's default effort (neither set nor recorded). 10 stores, 272 sessions, 3,020 memories |
| Answers | `claude-opus-5-6` through `claude -p`, effort high, no tools, no memory. The harness's own answer prompt and code, unchanged, pointed at a small local address (`relay.py` in the records) that passes each request on with the system prompt "Answer the user's message." **`claude -p` has no temperature setting, so the harness's temperature 0 was not applied.** Every call reported `claude-opus-5-6`; no call was retried |
| Judge | `gpt-4o-mini-2024-07-18` through the OpenAI API, the harness's own judge prompt and code |
| Backend | npm `counterparts` 0.4.12, through the bridge at tag [`om32-locomo`](https://github.com/mlapeter/counterparts-omnimemeval/tree/om32-locomo): the code of `om17-locomo`, unchanged, with the newer package. The run used a package built from commit `e328c86e0727a881ecb0338f032c36c334d7cf89` before that release. It still carried the number 0.4.11, which the stores' `meta.json` shows; it is not the published 0.4.11; the records list every line that differs: the version, the changelog, and one fix in the step that erases a deleted memory, which the run never used (0 deletions). All 1,540 searches repeated on both packages were identical |
| Harness | `f231d8c` with the same patch as our other runs. `TOPK=20`, `NUM_RUNS=1`, `LLM_WORKERS=6`; `--workers` 4 for the first 80 seconds, then 2, then 3 for the rest of ingestion, search and answers, and 4 for marking |
| Coverage | 1,540 of 1,540 questions `success` at search, answer and judge; none failed, skipped or excluded |
| Context Tokens | 6,227: 9,589,437 prompt tokens over 1,540 calls, as Claude Code reports them. That includes about 600 tokens Claude Code adds to every call (a one-line test prompt counted 621), and Claude's tokenizer differs, so it is not comparable token for token with our earlier 3,868; the prompts are about 2% longer in characters |

Single-Hop 814/841 (96.79), Multi-Hop 263/282 (93.26), Temporal 298/321 (92.83), Open-Domain 91/96 (94.79).

- **Where the gain comes from.** The same answer model on the saved searches of our 2026-12-10 run also scored 95.19 (gpt-4.1-mini
  scored 92.08 on them with the dated model). So the gain is mostly the answer model, not better memories.
- **How the answer model was chosen.** On these same questions, earlier the same day, by that replay. We also tried it on saved
  searches of BEAM 100K and HaluMem, where it did not beat gpt-4.1-mini (BEAM 71.75 against 77.29; HaluMem about 83.1 against 86.79, estimated from a sample); those rows are answered by gpt-4.1-mini.
- **A later experiment.** We searched and answered these same memories once more with an unreleased build, planned before this score was known. It scored 95.45 (1,470 of 1,540) and is not used for the row.
- **Interruptions.** Two planned stops during ingestion, to change the number of workers. Sessions under way finished, new ones were
  refused until the restart (398 "held" errors in the run log), and each session was written once, in date order.

The [run records](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-locomo-2026-12-23)
(archive SHA-256 `653b8c9cb9a7b0c52f0b8d611c1ef6a1b90b696c0fe855808d497df4a9643959`) hold the harness's output, the stores' writer records, `relay.py` with a receipt per answer, and
`recompute.py`, which recomputes these numbers. A complete rerun needs Claude for the writer and the answers.

To reproduce: bridge tag `om32-locomo`, with `COUNTERPARTS_WRITER_MODEL=claude-opus-5-6`, `COUNTERPARTS_WRITER_TRANSPORT=claude-p`,
`COUNTERPARTS_TIMEOUT=21600`, `COUNTERPARTS_REQUIRE_EXPLICIT_DIR=1`, `LLM_WORKERS=6`, `TOPK=20`, `ANSWER_MODEL=claude-opus-5-6`,
`ANSWER_BASE_URL=http://127.0.0.1:8733/v1` and `EVAL_MODEL=gpt-4o-mini-2024-07-18` in `.env.counterparts`. Set the two paths at the top of
`relay.py` (in the records, beside its `common.py`), then:

```bash
python3 relay.py 8733 receipts.jsonl &
./scripts/run_locomo_eval.sh --lib counterparts --env .env.counterparts --version my_run --workers 3 --save-model-input 1
```

## BEAM 100K and HaluMem runs, 2026-12-23

The BEAM 100K row, **76.67 +/- 32.43** (nugget, 400 questions), and the HaluMem Medium row, **87.91 (3,048 of 3,467)**, are one full run each,
with a fresh ingestion, by Mike LaPeter (Counterparts). They replace our 75.93 (2026-12-10) and 86.79 (2026-12-11), whose description stays below.

**How much these numbers show:**

- **BEAM is first among the Reproduced Results by 0.29 (Maasv 76.38). That is inside noise:** the uncertainty of one 400-question mean is about +/- 3.2 (95%).
  The same answer and judge models on our 2026-12-10 memories scored 77.29, so the new memories did not measurably help
  (-0.62, 95% range -2.89 to +1.71 over questions). Against our earlier row the difference is +0.74 (-1.47 to +2.94), and that row also used another route to the answer model.
- **HaluMem is second among the Reproduced Results, 26 answers behind EverOS (88.66).** The gain over our 86.79 is +1.12, with a 95% range of -0.21 to +2.47 over the 20 people
  (better for 14, worse for 4), so it may be no gain. The writer model and the package (0.4.8 to 0.4.12) both changed; we can't say which one any gain comes from.
- **With the recommended `gpt-4.1-mini-2025-04-14` as the writer, BEAM 100K scored 72.71** (2026-12-14, package 0.4.8), 4.58 below `claude-opus-5-5`'s memories with the same
  answer and judge models. We have no full HaluMem run with that writer: only a one-user setup check on 2026-12-14, whose score we did not read.
- **Every question had been seen** by our earlier development runs; see [Development on these questions](#development-on-these-questions).

| | BEAM 100K | HaluMem Medium |
|---|---|---|
| Time (PST) | 12:03 to 13:29 | 14:01 to 17:08 |
| Memory writing | `claude-opus-5-6` requested through `claude -p` (Claude Code 2.1.357 installed), at Claude Code's default effort (neither set nor recorded; nor were the model each call returned and any retries). The bridge still sets `MAX_THINKING_TOKENS=0`, but this model still thinks with it: in a check on 2026-12-23 it spent about 1,900 thinking tokens on a hard question with that setting (two of two calls). Same writer prompts as before: `07033ca143fd`, settle pass `f007fa7df96d` | the same; writer prompt `5771d091642d`, same owner-names map `5c8d8052a645` |
| Stores | 20 stores, 90 sessions in 603 parts, 5,477 memories (3,834 before) | 20 stores, 1,387 sessions in 1,441 parts, 17,802 memories (9,941 before) |
| Answers | `gpt-4.1-mini-2025-04-14` through the OpenAI API, the harness's own prompt and temperature | the same |
| Judge | `gpt-4o-mini-2024-07-18` through the OpenAI API, the harness's own prompt and code | the same |
| Adapter | bridge tag om32-beam-100k (`f18e51b`): the code of `om19-beam-100k`, unchanged, with npm `counterparts` 0.4.12 | bridge tag om32-halumem-medium (`558b748`): the code of `om21-halumem-medium`, unchanged, with npm `counterparts` 0.4.12 |
| Harness | `f231d8c` with the same patch as our other runs. `TOPK=20`, `NUM_RUNS=1`, `LLM_WORKERS=10`, `--workers 4` at every stage (2 before) | the same (`--workers` was 1 before) |
| Coverage | 400 of 400 `success` at search, answer and judge; none failed, skipped or excluded | 3,467 of 3,467, the same |
| Context Tokens | 4,510: 1,804,198 prompt tokens over 1 call per question | 3,300: 11,442,320 prompt tokens over 1 call per question |
| Interruptions | none: no pause and no restart | none: no pause and no restart |

BEAM by question type (40 each): abstention 83.75, contradiction resolution 90.00, event ordering 33.75, information extraction 83.18,
instruction following 93.12, knowledge update 72.50, multi-session reasoning 73.09, preference following 88.75, summarization 77.89, temporal reasoning 70.62.

HaluMem: Basic Fact Recall 633/746 (84.85), Memory Boundary 782/828 (94.44), Memory Conflict 699/769 (90.90),
Generalization & Application 626/746 (83.91), Multi-hop Inference 166/198 (83.84), Dynamic Update 142/180 (78.89).

- **The package.** As for LoCoMo, the runs used a package built from commit `e328c86e0727a881ecb0338f032c36c334d7cf89` before the 0.4.12 release. It still
  carried the number 0.4.11, which the stores' `meta.json` shows; it is not the published 0.4.11. The records list every line that differs: the version, the changelog, and one fix in the step that erases a deleted
  memory, which the runs never used (0 deletions). Every search of both runs was repeated with both packages: all 400 and all 3,467 were identical. The memories were not written again with 0.4.12.
- **How the answer model was chosen.** On these same questions, earlier the same day: `claude-opus-5-6` did not beat gpt-4.1-mini on saved searches of either board, with the
  harness's prompt or with a short added instruction (the runs are in the lists [below](#development-on-these-questions)).
- **A later experiment.** We searched and answered the BEAM memories once more with an unreleased build, planned before this score was known. It scored 76.28 and is not used for the row.

The [run records](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-beam-halumem-2026-12-23)
(archive SHA-256 `1ea741dd31607f901d1826a01a8cd5a01fab2fd9719f7bcb4b855620aadf6511`) hold the harness's output, the stores' writer records, the marks of the earlier runs compared here, and
`recompute.py`, which recomputes these scores, categories and comparisons. They include benchmark text: BEAM is CC BY-SA 4.0 and HaluMem CC BY-NC-ND 4.0
(records for non-commercial use with attribution, to check these results). A complete rerun needs Claude for the writer.

To reproduce: the run's bridge tag, the BEAM or HaluMem block of the template, `COUNTERPARTS_WRITER_MODEL=claude-opus-5-6`, `LLM_WORKERS=10`, `TOPK=20`, and for HaluMem the
[owner-names map](#person-lines-halumem), then:

```bash
./scripts/run_beam_eval.sh    --lib counterparts --env .env.counterparts --version my_run --scale 100k --workers 4 --save-model-input 1
./scripts/run_halumem_eval.sh --lib counterparts --env .env.counterparts --version my_run --variant medium --workers 4 --save-model-input 1
```

## LongMemEval-S run, 2026-12-28

The LongMemEval-S row, **98.40 (492 of 500)**, is one full run by Mike LaPeter (Counterparts), our first full run on this benchmark in this harness.

**How much this number shows:**

- **It is not a comparison of memory systems alone.** `claude-opus-5-6` wrote the memories, made the second searches and answered. On the 273 questions we
  tuned on, the same memories with one search scored 236, 239 and 240 when the recommended `gpt-4.1-mini-2025-04-14` answered, 259 when `claude-opus-5-6`
  answered, and 266 (of 272), 270 and, in this run, 268 with the second search added. We have no LongMemEval-S run written by the recommended memory model.
- **The setup was tuned on 273 of these 500 questions** (the dataset's first 273: all single-session-user, multi-session and preference questions and 40 temporal ones).
  This run got 268 of them (98.17), and 224 of the other 227 (98.68).
- **The other 227 are not a clean held-out set.** Their questions were not searched, answered or read in this round of tuning (December 26 to 28); one count of replaced memories
  covered some of their stores, without the questions. But our own harness ran all 500
  questions several times in October 2026, we read some of the misses then, and the writer prompt comes from that time.
- One run has noise: the same setup gave 266 of 272, 270 and 268 on the same 273 questions.

| | |
|---|---|
| Memory writing | `claude-opus-5-6` requested through `claude -p`, at Claude Code's default effort (neither set nor recorded), with BEAM's writer prompt (`3f68df3491a1`), no settle pass and no due dates. Each haystack session is one `add` at its own date, in time order. 500 stores, 23,867 sessions, 162,909 memories |
| Search | `recall` as in our other runs (`TOPK=20`, the question's date as the clock), then the [second search](#second-search-longmemeval-s): on 208 of the 500 questions, 576 searches in all |
| Answers | `claude-opus-5-6` through `claude -p`, effort high, no tools, no memory: the harness's own answer prompt and code, unchanged, pointed at a small local address (`relay.py` in the records), as in our [LoCoMo run](#locomo-run-2026-12-23). **`claude -p` has no temperature setting, so the harness's was not applied.** Every call reported `claude-opus-5-6`; no call was retried |
| Judge | `gpt-4o-mini-2024-07-18` through the OpenAI API, the harness's own judge prompt and code, one mark per question |
| Backend | Searched with npm `counterparts` 0.4.13, through the bridge at tag [`om40-longmemeval-s`](https://github.com/mlapeter/counterparts-omnimemeval/tree/om40-longmemeval-s). The memories had been written with the same package as our 2026-12-23 runs (built from commit `e328c86e0727a881ecb0338f032c36c334d7cf89`, numbered 0.4.11, one fix before 0.4.12); they were not written again with 0.4.13 |
| Harness | `f231d8c` with the same patch as our other runs, which already carried the LongMemEval support this page's adapter now has. `TOPK=20`, `NUM_RUNS=1`, `LLM_WORKERS=6`, `--workers 6` (6, then 8, while writing) |
| Data | `longmemeval_s_cleaned.json`, SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`, all 500 questions, answer keys unmodified |
| Coverage | 500 of 500 `success` at search, answer and judge; none failed, skipped or excluded |
| Context Tokens | 8,757: 4,378,442 prompt tokens over 500 answer calls, as Claude Code reports them, including about 600 tokens it adds to every call. **The second search's own call is not in that number**: on every question a model also reads the first result, about 5,400 tokens judging by the answer prompts without a second search. Its real token counts were not kept |

Single-session user 69/70 (98.57), single-session assistant 56/56 (100), single-session preference 30/30 (100), temporal reasoning 130/133 (97.74),
multi-session 130/133 (97.74), knowledge update 77/78 (98.72).

- **When.** Memories were written on December 23, 26 and 27, 2026, with pauses for our Claude usage limit, a laptop off wall power and changes of worker count.
  At each pause, sessions under way finished and new ones were refused; every session was written once. Search, answers and marks took 11 minutes on
  December 28, without a pause or a retried step.
- **Copies.** The run searched copies of the stores. While the later stores were still being written, copies of the first 273 were used for the development runs
  below. Nothing about the writing changed because of them.
- **Declared first.** The setup, the rule that this one run is the number whatever it is, and an expected range (95.5 to 98) were written down on December 27, before the
  writing finished (in our private log, not committed beforehand).
- **The adapter as submitted.** The LongMemEval support in this repository differs from the patch that ran only as described under
  [Harness commit and adapter](#harness-commit-and-adapter). For all 23,867 sessions and 500 questions both send the bridge identical requests, and the submitted adapter with
  the tagged bridge finds the same first result on all 500.

The [run records](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-longmemeval-s-2026-12-28)
(archive SHA-256 `3d056d93ce12b5937864a06f8c849a0c690cbb4bf6fea574a7a813808b75d02a`) hold the harness's output, a receipt per answer, the stores' writer records, hashes of the adapter, package and harness files that ran, the marks of the development runs, and
`recompute.py`, which recomputes these numbers. A complete rerun needs Claude for the writer, the second search and the answers.

To reproduce: bridge tag `om40-longmemeval-s`, the LongMemEval block of the template, `LLM_WORKERS=6`, `TOPK=20`, `ANSWER_MODEL=claude-opus-5-6`,
`ANSWER_BASE_URL=http://127.0.0.1:8656/v1` and `EVAL_MODEL=gpt-4o-mini-2024-07-18` in `.env.counterparts`. Set the two paths at the top of `relay.py`
(in the records, beside its `common.py`), then:

```bash
python3 relay.py 8656 receipts.jsonl &
./scripts/run_lme_eval.sh --lib counterparts --env .env.counterparts --version my_run --workers 6 --save-model-input 1
```

### Second search (LongMemEval-S)

A live assistant that finds something missing asks its memory again. With `COUNTERPARTS_SEARCH_AGAIN=3` the bridge does the same: after the first `recall`,
`COUNTERPARTS_SEARCH_MODEL` (`claude-opus-5-6`, through `claude -p`, effort high, no tools) reads the question, its date and that result, and may ask up to
3 more recall questions, once. Each answer (10 results) is added below, under the question asked. The prompt is the same for every question (`src/again.ts` in the bridge); the
model sees no question type, no answer and nothing about the benchmark. If a reply can't be read it is asked for again, twice at most, and then the search fails.

This is a benchmark adapter feature, off by default. It is not part of the `counterparts` package, whose `recall` makes no model call. Our other rows were run without it. It needs Claude Code even when
the writer uses the `api` transport.

## Result provenance

This section covers our earlier rows: BEAM 100K and LoCoMo (2026-12-10) and HaluMem Medium (2026-12-11), all produced by Mike LaPeter
(Counterparts). The current rows are described above: [LoCoMo](#locomo-run-2026-12-23), [BEAM 100K and HaluMem](#beam-100k-and-halumem-runs-2026-12-23), [LongMemEval-S](#longmemeval-s-run-2026-12-28).
Each cell is one full run with a fresh ingestion. Each run was declared in our run log before it started,
with the rule that its number is the submitted row whatever it is; no run was repeated.

| | |
|---|---|
| Harness | OmniMemEval at commit [`f231d8c`](https://github.com/MemTensor/OmniMemEval/tree/f231d8c815a165b8be730cc11976e3c9b08710f2), with the adapter's harness entries applied as one patch: [`omnimemeval-counterparts-f231.patch`](https://github.com/mlapeter/counterparts-omnimemeval/blob/8c4169007371cd16d2cf16b231f00b87cc760445/harness/omnimemeval-counterparts-f231.patch), SHA-256 `00b7e2a0d6bd0a34f4fb9695837a594c60ee2c5d83bab9baa5395bd6dac41f08`. Every run's `experiment_config.sh` records `git_commit=f231d8c`, `git_dirty=9`: the patch's nine files. See [Harness commit and adapter](#harness-commit-and-adapter) |
| Backend | npm `counterparts` 0.4.8 (integrity `sha512-p2+5Fz6F…`, as published), through the bridge [counterparts-omnimemeval](https://github.com/mlapeter/counterparts-omnimemeval) at tag `om17-locomo` (LoCoMo, [`4521e7f`](https://github.com/mlapeter/counterparts-omnimemeval/tree/4521e7f61759768d1dfccc829e6ad9756f9d259a)), `om19-beam-100k` (BEAM, [`3e2e77d`](https://github.com/mlapeter/counterparts-omnimemeval/tree/3e2e77d5c9d86fba583c88999c23dd10d8a9707d)) and `om21-halumem-medium` (HaluMem, [`10c9fcc`](https://github.com/mlapeter/counterparts-omnimemeval/tree/10c9fcc38483dcbddf77d4b79afedba4ef349f26)) |
| Memory writing | `claude-opus-5-5` requested through `claude -p` (Claude Code 2.1.345; Claude Code 2.1.346 was installed at 12:58 MST during the HaluMem ingestion, so later HaluMem calls likely used it). Thinking on at Claude Code's default effort (`MAX_THINKING_TOKENS=0` is set but not honored by this model; see [Writer model](#writer-model)). Neither the CLI version, the effort, the thinking tokens nor the model id each call returned was recorded per call; each store's `meta.json` records the requested model, the transport and the prompt SHA. Every session was read during the run by `add()`; no store was built beforehand |
| Writer prompts | LoCoMo `82aefc278898`; BEAM `07033ca143fd`; HaluMem `5771d091642d` (BEAM's with the person lines); settle pass `f007fa7df96d`; HaluMem owner-names map `5c8d8052a645` (first 12 hex of SHA-256, as the bridge pins them) |
| Search | `recall` in `facts` mode, `TOPK=20`, no generative model, as under [How it answers the harness](#how-it-answers-the-harness) |
| Answer and judge | LoCoMo and BEAM: requested through OpenRouter as `openai/gpt-4.1-mini` (undated alias) and `openai/gpt-4o-mini-2024-07-18`; the answer-token receipts record the requested ids. OpenRouter does not confirm the dated answer-model revision or equivalence to direct OpenAI calls; this does not establish that a different model was used. HaluMem: `gpt-4.1-mini-2025-04-14` and `gpt-4o-mini-2024-07-18` through the OpenAI API. The harness's own prompts and metrics; `LLM_WORKERS=10`, `NUM_RUNS=1` |
| Embeddings | the package's local static embedding model `potion-base-8M` |
| Deployment | local, in-process, one store per user under `COUNTERPARTS_STATE_DIR` |
| Machine | one Apple silicon laptop (macOS), Python 3.13.3, bun 1.3.10 |
| Data | LoCoMo `locomo10.json` (SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`), the 1,540 questions of categories 1–4; BEAM 100K `beam_100k.json` (`613b85b9e5eca98b88de25bedb7490f1dbf61ae4c361d544452feea19bfa18a3`), 20 conversations, 400 questions; HaluMem `HaluMem-Medium.jsonl` (`486fbc130a5c8781a2af27ffa508a1d7855245137aa449c193ac4d29c45634e7`), 20 users, 3,467 questions. Prepared by the harness's scripts; answer keys unmodified |

| Benchmark | Started (MST) | `--workers` | Stores | `add()` calls | Writer calls | Questions | Score | Answer prompt tokens / calls | Context Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo | 12-10 17:03 | 2 | 10 | 272 | 272 | 1,540 | 1,401 right, 90.97 | 5,956,679 / 1,540 | 3,868 |
| BEAM 100K | 12-10 17:58 | 2 | 20 | 90 | 603 + 602 settle | 400 | nugget 75.93 +/- 33.63 | 1,785,203 / 400 | 4,463 |
| HaluMem Medium | 12-11 07:53, resumed 09:10 | 1 | 20 | 1,387 | 1,441 + 1,441 settle | 3,467 | 3,009 right, 86.79 | 11,602,933 / 3,467 | 3,347 |

Writer calls count parts written and settle passes; retries, if any, were not recorded. Stores hold 1,611 memories
(LoCoMo), 3,834 (BEAM) and 9,941 (HaluMem).

LoCoMo categories: Single-Hop 796/841 (94.65), Multi-Hop 247/282 (87.59), Temporal 286/321 (89.10),
Open-Domain 72/96 (75.00). HaluMem: Basic Fact Recall 603/746 (80.83), Memory Boundary 783/828 (94.57),
Memory Conflict 699/769 (90.90), Generalization & Application 630/746 (84.45), Multi-hop Inference 164/198
(82.83), Dynamic Update 130/180 (72.22).

The [run records](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12)
(archive SHA-256 `ac6d071b1db5b918f2a673d2361c66cb986523f0b36e2a133ba541116aa58a7e`) hold, for each run, the harness's own output files (per-question search
results, responses with model input, judged answers, grades, stage status files, answer-token receipts,
`experiment_config.sh`, the run log and report), each store's `meta.json` (writer, transport, prompt SHAs,
token counts, live-write counts), the settings with credentials and local paths removed, the run-log entries
that declared each run (see the records' README on their times), the launch scripts, the harness's Python
packages, a `SHA256SUMS` of every file, and `recompute.py`, which recomputes
from those files the scores, categories, coverage, answer tokens and Context Tokens, the requested model
ids, and the store counts above (stores, sessions, memories, parts, settle passes and settles, due dates,
writer model, transport, package version and prompt SHAs). It does not recompute dates, times or the
Claude Code versions. Public records support artifact arithmetic and answer/judge replay; a
complete rerun also needs a Claude subscription or Anthropic API access for the writer.

- **Coverage.** Every item's recorded status is `success` at the search, answer and eval stages; no item
  failed, timed out or was skipped. Ingestion stored all 272 LoCoMo sessions, all 90 BEAM batches and all
  1,387 HaluMem sessions. The denominators are all 1,540, 400 and 3,467 questions.
- **Context Tokens** is answer prompt tokens divided by answer calls, none estimated, as each run's
  `exp_report.md` prints it. The `context_tokens` in `grades.json` is a different count, of the retrieved
  context alone (HaluMem 3,121); for LoCoMo it is larger (6,814) because it counts the two identical speaker
  contexts before the response stage merges them.
- **Repetitions.** One run per benchmark. No run is combined with another.

### Harness commit and adapter

**LongMemEval support (added 2026-12-28).** The runs' patch carried it from the start and the first submission left it out; it is now in the adapter as it ran: sessions
in time order, the question's date passed to the bridge in LongMemEval mode, and `counterparts_search` in place of `generic_text_search`. LoCoMo, BEAM and HaluMem still send
the query only. The rest of this section describes the first submission.

When the adapter was submitted, `main` had one commit after `f231d8c`, a documentation change (`a019814`); no harness code differed. The
adapter in this PR differs from the patch the runs used in four ways that do not change what is stored or
searched for these ids: user ids are now validated instead of mapped (every id in the three runs was
already its own directory name, so the store paths are unchanged); `counterparts` is listed among the
libraries that receive `chat_time`, the behavior the runs got through the harness's fallback for an
unlisted library; the LongMemEval support the runs' patch also carried is left out of this PR; and with it
the search dispatch is now `generic_text_search` instead of a wrapper that also passed LongMemEval's
question date, which for LoCoMo, BEAM and HaluMem sent the same request (the query only). An offline check
ran each benchmark's own ingestion and search code through both versions against a stand-in bridge that
records every request (argv, working directory, environment and stdin), for every session and question of
the three runs (LoCoMo 272 adds and 1,540 searches, BEAM 100K 90 and 400, HaluMem 1,387 and 3,467), with
the runs' settings: the requests were identical, the harness's search output files were identical, and the
replayed store names, session order and questions per store equal the reported runs'. Changing one
`chat_time`, one setting or `--top-k` in a single request was flagged in each case. The check's scripts and
results are in the [run records](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12).

| Run | Harness as run | Bridge as run | Adapter as submitted |
|---|---|---|---|
| LoCoMo, 2026-12-10 | `f231d8c` + patch | `om17-locomo` | this PR |
| BEAM 100K, 2026-12-10 | `f231d8c` + patch | `om19-beam-100k` | this PR |
| HaluMem Medium, 2026-12-11 | `f231d8c` + patch | `om21-halumem-medium` | this PR |

### What differs from a clean run

1. **BEAM plan markers.** BEAM user turns carry plan markers (`->-> b,t`); the bridge removes them
   before the writer reads a turn.
2. **One day per batch.** The bridge writes each BEAM batch as one lived day (its `time_anchor`), each
   user/assistant pair stamped a minute after the last, from 09:00.
3. **Live writes (BEAM, HaluMem).** See [Setup](#setup): due dates and the settle pass are a live session's
   behavior, worded for one user with an assistant. The settle pass is an extra writer call per part.
4. **Person lines (HaluMem).** The writer is told the user's name, and two benchmark-specific instructions
   about its own words are changed; see [Person lines](#person-lines-halumem).
5. **Photo captions (LoCoMo).** A shared photo's `blip_caption` is passed to the writer with its turn.
6. **Interruptions** (observed by the run author; not in the harness's records). BEAM: the laptop slept for
   about 18 minutes during ingestion; the two batches in flight
   finished after it woke, and every batch was recorded as stored once. HaluMem: the run was stopped at
   07:57 MST, 4 minutes into ingestion, after 9 of 1,387 sessions, to check how the rows would be classified
   (later asked in [#30](https://github.com/MemTensor/OmniMemEval/issues/30)), and resumed at 09:10 on the
   same stores; a session already written is skipped by its key, so every session was written once. During
   the stop the answer and judge settings were changed from OpenRouter to the OpenAI API with dated ids;
   no search, answer or judge step had run.
7. **Bridge test.** One of the bridge's own fixture tests (B3) expects a recall over an empty time
   window to return nothing. Counterparts 0.4.8 changed that product behavior: such a recall now falls
   back to results outside the window. The runs used 0.4.8's behavior; the fixture still describes
   0.4.7's.

### Development on these questions

Counterparts was developed with these benchmarks. LoCoMo, BEAM and HaluMem have no development split, and we used
LongMemEval-S's questions too; every reported number is on questions that earlier runs had seen. After runs, missed questions were
read and sorted by cause; product changes released in 0.4.5 through 0.4.8 (among them time-window reading
and whole memories in recall), some recall fixes since then, and the bridge's live writes and person lines came from those reads. These
scores are therefore not independent held-out estimates.

Earlier runs in this harness ("answer-only" re-runs search, answer and judge on an earlier run's stores;
the writer is Claude Haiku 5.5 through 0.4.3, Claude Opus 5.5 from 0.4.7, unless the row says otherwise; answers are by gpt-4.1-mini unless the row says otherwise):

**LoCoMo** (1,540 questions unless noted)

| Date | Kind | Package / build | Writer | Score |
|---|---|---|---|---:|
| 12-01 | pilot, conversation 26 only (152 q) | 0.4.2 | Haiku | 91.45 |
| 12-01 | full | 0.4.3 | Haiku | 87.66 |
| 12-01 | answer-only on those stores: rerun; two unreleased recall builds | 0.4.3; PR builds | Haiku | 87.60; 88.38, 88.51 |
| 12-10 | full | 0.4.7 | Opus | 90.45 |
| 12-10 | answer-only on those stores: rerun; unreleased builds (x2 each) | 0.4.7; master builds | Opus | 90.19; 90.26, 90.39; 91.75, 91.36 |
| 12-10 | reported row until 2026-12-23, full | 0.4.8 | Opus | 90.97 |
| 12-14 | that run's answer and judge stages again, dated OpenAI models | 0.4.8 | Opus | 92.08 |
| 12-14 | full, written by `gpt-4.1-mini-2025-04-14`, dated OpenAI models | 0.4.8 | gpt-4.1-mini | 87.40 |
| 12-15 | answer-only on those stores: top-k 30; unreleased build | 0.4.8; master build | gpt-4.1-mini | 87.66; 87.79 |
| 12-15 | answer-only on the 12-10 Opus stores, unreleased build, dated models | master build | Opus | 91.69 |
| 12-23 | the 12-10 run's saved searches answered by `claude-opus-5-6` | 0.4.8 | Opus | 95.19 |
| 12-23 | **reported row**, full, written and answered by `claude-opus-5-6` | 0.4.12 | Opus 5.6 | **95.19** |
| 12-23 | answer-only on those stores, unreleased build, answered by `claude-opus-5-6` | master build plus one open change | Opus 5.6 | 95.45 |

**BEAM 100K** (400 questions)

| Date | Kind | Package / build | Writer | Nugget |
|---|---|---|---|---:|
| 12-01 | full | 0.4.3 | Haiku | 71.62 |
| 12-03 | answer-only on those stores: rerun; 0.4.5 | 0.4.3; 0.4.5 | Haiku | 71.22; 72.26 |
| 12-10 | full, live writes | 0.4.7 | Opus | 73.44 |
| 12-10 | answer-only on those stores: rerun; unreleased build (x2) | 0.4.7; master build | Opus | 72.07; 73.82, 74.82 |
| 12-10 | reported row until 2026-12-23, full, live writes | 0.4.8 | Opus | 75.93 |
| 12-11 | answer-only on that run's stores, 362 questions, dated OpenAI models: as they were (x3); with the settle pass's links withdrawn (x3) | 0.4.8 | Opus | 76.19, 76.36, 76.11; 76.10, 76.28, 76.26 |
| 12-14 | answer-only on the 12-10 row's searches, dated OpenAI models | 0.4.8 | Opus | 77.29 |
| 12-14 | full, written by `gpt-4.1-mini-2025-04-14`, dated OpenAI models | 0.4.8 | gpt-4.1-mini | 72.71 |
| 12-15 | answer-only on the two 12-14 rows' stores, unreleased build | master build | Opus; gpt-4.1-mini | 77.35; 71.82 |
| 12-23 | the 12-10 row's saved searches answered by `claude-opus-5-6` | 0.4.8 | Opus | 71.75 |
| 12-23 | the same with a short added answer instruction, 200 of the questions (gpt-4.1-mini without it: 78.01 on those) | 0.4.8 | Opus | 76.16 |
| 12-23 | **reported row**, full, live writes, dated OpenAI models | 0.4.12 | Opus 5.6 | **76.67** |
| 12-23 | answer-only on those stores, unreleased build, dated OpenAI models | master build plus one open change | Opus 5.6 | 76.28 |

**HaluMem Medium** (3,467 questions)

| Date | Kind | Package / build | Writer | Score |
|---|---|---|---|---:|
| 12-01 | full | 0.4.3 | Haiku | 78.02 |
| 12-02 | answer-only on those stores, unreleased recall build | PR build | Haiku | 81.66 |
| 12-10 | full, live writes and person lines | 0.4.7 | Opus | 85.46 |
| 12-11 | answer-only on those stores (x2 each) | 0.4.7; 0.4.8 | Opus | 85.72, 85.46; 86.44, 86.70 |
| 12-11 | reported row until 2026-12-23, full, live writes and person lines | 0.4.8 | Opus | 86.79 |
| 12-23 | that run's saved searches answered by `claude-opus-5-6`: its 458 misses and 300 of its right answers | 0.4.8 | Opus | about 83.1 (estimate) |
| 12-23 | the same with a short added answer instruction, 1,710 of the questions (gpt-4.1-mini without it: 85.61 on those) | 0.4.8 | Opus | 85.38 |
| 12-23 | **reported row**, full, live writes and person lines | 0.4.12 | Opus 5.6 | **87.91** |
| 12-27 | Dynamic Update questions only (180), those stores, unreleased build, answered by `claude-opus-5-6`: one search; with the second search | master build | Opus 5.6 | 76.67; 83.33 |

There is no full HaluMem run written by `gpt-4.1-mini-2025-04-14`.

**LongMemEval-S**, people 0-272 only (273 questions) unless noted; all on copies of the reported run's stores, dated OpenAI models

| Date | Search | Answers | Right |
|---|---|---|---:|
| 12-26, 12-27 | as in 0.4.12, 20 results (x3) | gpt-4.1-mini | 232, 233, 235 |
| 12-26 | a draft search change, not released: 20 results; 50 results | gpt-4.1-mini | 239; 240 |
| 12-26 | as in 0.4.12, 20 results | Opus 5.6 | 252 |
| 12-26 | that draft: 20 results; 50 results | Opus 5.6 | 261; 265 |
| 12-27 | as in 0.4.13, 20 results (x3) | gpt-4.1-mini | 236, 239, 240 |
| 12-27 | as in 0.4.13: 20 results; 50 results | Opus 5.6 | 259; 264 |
| 12-27 | 20 results and the second search, made by a script (x2) | Opus 5.6 | 270, 270 |
| 12-27 | the second search built into the bridge (one search failed on a stray comma, since forgiven) | Opus 5.6 | 266 of 272 |
| 12-27 | the reported setup, second run | Opus 5.6 | 270 |
| 12-28 | **reported row**, all 500 questions, 0.4.13 | Opus 5.6 | **492 of 500** |

After these runs we read misses among the 273; the 0.4.13 change that keeps a time word in a question from hiding its topic, the second search and the choice of answer
model came from that. Some of the 273 (five people, then seven) were also run several times to rehearse the reported run. In October 2026 our own harness, with other
answer models and judges, ran all 500 questions several times (scores such as 440, 447, 452 and 462 right), and we read some of the misses.

Each reported row is the first full run on the code of the package it names (for 2026-12-23, built just before its release);
it was declared before it ran
(the 2026-12-23 declarations were not committed beforehand; their times are the run author's record) and is not the best of several. One-conversation and one-user smoke runs, used only to check a setup, are
not listed. BEAM 1M and 10M runs, on other data, are not listed.

One re-evaluation of the 2026-12-10 runs bears on their answer path: on 2026-12-14 the answer and judge stages
of the LoCoMo and BEAM runs were replayed on their own search results through the OpenAI API with the dated
models (LoCoMo 92.08, BEAM 77.29). It was not used for any row, although its BEAM score is higher than the current row's. Its per-question BEAM marks are in the
2026-12-23 records; the rest is available on request.
