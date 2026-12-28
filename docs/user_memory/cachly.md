# cachly

cachly is a persistent memory service for AI agents (the "Brain"). It stores
what an agent learned as text records, indexes them with embeddings in Valkey,
and returns the most relevant records for a query.

The `cachly` adapter talks to a self-hosted add/search service that follows the
AML contract `memory-api-v1.1` and sits in front of a cachly Brain (Valkey plus
an embedding service). The adapter is an HTTP client only; it does not start
or embed anything itself.

- Source: <https://github.com/cachly-dev/cachly-mcp> (Apache-2.0). Verified
  against `@cachly-dev/mcp-server` 0.10.218 (LoCoMo), the service of 0.10.253
  (BEAM 100K) and the service at cachly-mcp commit `9ad8c8aee423`
  (LongMemEval; 0.10.253 plus a time-zone fix). These are the services of the
  [earlier runs](#earlier-runs). The runs of 2026-12-28 used a service build
  from a private repository; see [2026-12-28 run](#2026-12-28-run).
- Service code for the add/search endpoints of the earlier runs:
  <https://github.com/cachly-dev/cachly-mcp/tree/main/aml-service> (contract,
  start and settings in its README).

## Setup

From the OmniMemEval repository root, use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_user_memory.txt
cp env_examples/.env.cachly .env.cachly
```

Start the service in front of a cachly Brain (Valkey and the embedding service
must be reachable by the service). Then edit `.env.cachly`:

| Variable | Meaning |
| --- | --- |
| `CACHLY_AML_URL` | Base URL of the service, for example `http://127.0.0.1:8780`. Required. |
| `CACHLY_AML_KEY` | Bearer key of the service. Required. Keep it out of version control. |

Configure the answer and judge endpoints and keys locally for benchmark runs.
The adapter smoke below calls neither model. Never commit the populated file.

## Service contract

All calls send `Authorization: Bearer <CACHLY_AML_KEY>` and JSON bodies.

| Route | Request | Response |
| --- | --- | --- |
| `POST /v1/memory/add` | `request_id`, `user_id`, `session_id`, `messages[]` (`role`, `content`, optional `timestamp` in Unix ms) | `success`, `request_id`; returns once the records are searchable |
| `POST /v1/memory/search` | `query`, `user_id`, `top_k` | `data[]`, each with `content` |
| `POST /v1/memory/delete` | `user_id` | `deleted` (`true` or `false`); an unknown user is not an error |

Behaviour of the adapter:

- Each `user_id` has its own isolated store; a search only sends the `user_id`
  it was asked for.
- A message with a speaker name is sent as `Name: text`, unless the text
  already starts with `Name:`. The role is `user` or `assistant`.
- `chat_time` (LoCoMo format `1:56 pm on 8 May, 2023`, ISO strings, or numbers)
  becomes the Unix-millisecond `timestamp`. Unparseable times are omitted.
- `request_id` is `omni:` plus the first 32 hex characters of the SHA-256 of
  `[user_id, messages]`, so a repeated add of the same data carries the same
  id. `session_id` equals `user_id`.
- Search returns the `content` of each hit, one per line, in the order the
  service returns them. When the service marks its response
  `"ordnung": "zeit"` (records oldest first), the first line is
  `(Memories in chronological order, oldest first; when two memories
  disagree, the later one is the current state.)`. The service of cachly
  0.10.253 does this by default; `AML_ZEITORDNUNG=aus` in the service
  environment returns the records in rank order without the mark.
- HTTP 4xx (except 429) raises at once. 429, 5xx and connection errors are
  retried by the shared `_retry` helper.
- The service returns up to `top_k` records; cachly caps a single search at 20.

LoCoMo: cachly keeps one shared store per conversation, like Supermemory,
Backboard and Hindsight. Each session is added once, under the speaker A
`user_id`, and both speakers are answered from that store (`shared_conv_search`).
The answer step then merges the two identical speaker sections into one block.
A message that shares a photo keeps the photo description LoCoMo ships with it
(`blip_caption`), appended as ` [image: ...]`, as the Hindsight client does.

## Non-default settings

| Setting | Value | Why |
| --- | --- | --- |
| `CACHLY_ADD_TIMEOUT` | `3600` | An add waits until all embeddings are written; long conversations take minutes. |
| `CACHLY_SEARCH_TIMEOUT` | `120` | Seconds per search call. |
| `TOPK` | `20` | Records requested per query. |
| `LLM_WORKERS` | `10` | Runner default. |

Answer model `gpt-4.1-mini-2025-04-14` and judge model
`gpt-4o-mini-2024-07-18` are set in the template, as in the Evaluation Setup.
The embedding models and Valkey settings belong to the service, not to this
adapter. The [earlier runs](#earlier-runs) embed with `bge-m3` (query and
records) and `qwen3-embedding:0.6b` (second record vector), both served by
Ollama: on CPU behind the cachly API for LoCoMo, on a rented GPU behind a local
stand-in for the same API for LongMemEval and BEAM 100K. When the service has a
cachly API token, search also asks the API's cross-encoder reranker
(`POST /api/v1/rerank`) to reorder the top 25 candidates, with a 2,500 ms limit;
`CACHLY_LESER=off` in the service environment switches it off. The run of
2026-12-28 embeds with `bge-m3` only and reorders with the public
`bge-reranker-v2-m3`; see [2026-12-28 run](#2026-12-28-run).

## Adapter smoke

Against a running service, this ingests one user, searches, and deletes it:

```bash
python - <<'PY'
from scripts.client_factory.registry import create_client

client = create_client("cachly")
try:
    client.add([{"role": "user", "content": "My favorite drink is green tea."}], "smoke-1")
    assert "green tea" in client.search("favorite drink", "smoke-1", 20)
finally:
    client.delete("smoke-1")
print("add=1 search=1 delete=1")
PY
python -m pytest scripts/tests/unit/test_cachly_client.py -q
```

The unit tests need no service: they patch `requests`.

Run a suite from the repository root after configuring `.env.cachly`:

```bash
./scripts/run_locomo_eval.sh --lib cachly --env .env.cachly
```

## Result provenance

The cachly rows in [results.md](./results.md) are the run of 2026-12-28,
described first. The rows it replaces (runs of 2026-10-30 to 2026-11-14) and
their evidence are kept under [Earlier runs](#earlier-runs). Both were produced
by Heinrich Neb (cachly) with the answer and judge models of the template.

### 2026-12-28 run

One answer and judge pass (`NUM_RUNS=1`) over all questions of each benchmark,
with one setting for all three. Each cell in the result tables is this run.

| Benchmark | Questions | Score | Failed / skipped | Context Tokens | Add P50 / Search P50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 1,540 | 91.56 | 0 / 0 | 7,038 | 90.3 / 539.4 |
| LongMemEval | 500 | 90.40 | 0 / 0 | 6,371 | 374.1 / 534.1 |
| BEAM 100K | 400 | 75.70 +/- 32.84 | 0 / 0 | 6,597 | 3,836.0 / 537.5 |

Context Tokens is answer prompt tokens divided by answer calls (LoCoMo
10,837,916 / 1,540; LongMemEval 3,185,547 / 500; BEAM 100K 2,638,979 / 400). For
LoCoMo the pipeline's `grades.json` shows 13,515, because it counts the search
context before the answer step merges the two identical speaker sections. The
+/- figure is the per-question standard deviation printed by the harness.
Latencies are the harness's, measured over loopback on the host that ran the
service; they are not in the result tables.

- **Records.** The [public evidence release](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-results-20261228)
  provides the [archive](https://github.com/cachly-dev/OmniMemEval/releases/download/cachly-results-20261228/cachly-omnimemeval-20261228.tar.gz),
  whose SHA-256 is `b6828a376a12e73a3b8efec12048ebe6c71fd00daac61db3c2501076877e95c3`.
  For each benchmark it holds the search context, answer and verdict of every
  question, the stage status files, the answer token receipts and the harness
  report and run settings. It also holds the unchanged cap state file of the
  forwarding service below with a summary of it, the settings in words
  (`service_settings.json`), `recompute.py` and a `MANIFEST.json` with file
  hashes. `recompute.py` reproduces every cell of the three rows from the
  per-question records. Search, answer and judge report success on all
  questions and no failed or skipped records. We did not replay the answer and
  judge stages from the archive.
- **Timing.** Ingestion and search for the three benchmarks ran on 2026-12-28
  from 01:18 to 02:49 CET (BEAM 100K, then LongMemEval, then LoCoMo) and the
  search results were stored. The answer and judge stages ran once on those
  stored results, from 02:49 to 03:11 CET (BEAM 100K, LongMemEval, LoCoMo in
  turn). LongMemEval ran without streaming; the earlier run streamed.
- **Harness.** OmniMemEval commit `f3d8d35cfce8aead40e028eaea243f0fc25a162a`
  (main at the time), clean working tree, this adapter as merged in #20 with no
  local patch. Answer model `gpt-4.1-mini-2025-04-14`, judge model
  `gpt-4o-mini-2024-07-18`, top-k 20, `LLM_WORKERS` 10, `WORKERS` 2.
- **Forwarding service.** Answer and judge requests went to a local
  pass-through service on `127.0.0.1`. It forwarded each request body unchanged
  to the OpenAI API (`https://api.openai.com/v1`), accepted only the two dated
  model names above, and capped spending at 16.50 USD by reserving the
  worst-case price of each call first. Its cap state file shows 5,358 calls,
  none refused, 7.4946 USD booked. The harness token receipts account for 2,440
  answer calls and 878 BEAM 100K judge calls; the remaining 2,040 equal one
  judge call per LoCoMo question and per LongMemEval question, so no call was
  repeated. The receipts report usage for all answer calls and name
  `gpt-4.1-mini-2025-04-14` (the model name of the first API response of the
  stage); for BEAM 100K they also name `gpt-4o-mini-2024-07-18` for the judge
  calls. The harness does not track the judge calls of LoCoMo and LongMemEval,
  so the model name the API returned for those is not recorded.
- **Service build.** The service answers the same AML contract
  (`memory-api-v1.1`) as the earlier runs, so this adapter and its requests are
  unchanged. The build is from a private repository (commit
  `6d6b1fa80edcc8b56fa56ab9249dc5a029170508`). The public
  [cachly-mcp](https://github.com/cachly-dev/cachly-mcp) repository does not
  contain it or the settings below, so these rows cannot be reproduced from
  public code.

Query-time settings of that build, in words. The counts are searches in which
the setting was applied, read from the service's own counters during the search
stage; the counters are not stored in the archive. For date anchoring, the
stored contexts show a visible annotation of the form `[phrase = date]` in
fewer searches (565 of 1,540, 116 of 500 and 12 of 400, counted by us); the two
counts measure different things, applied versus visible.

| Setting | Value |
| --- | --- |
| Context budget | At most 28,672 bytes of retrieved text per question. The stored contexts (with the time-order line and headings) average 27.8 KB per speaker section (LoCoMo), 27.9 KB (LongMemEval) and 28.0 KB (BEAM 100K); the largest is 28,696 bytes (LongMemEval) and 28,781 bytes (BEAM 100K). |
| Date anchoring | A relative time phrase such as "yesterday" in the retrieved text is followed by the calendar date it resolves to, for questions that need a date: 578 of 1,540 (LoCoMo), 250 of 500 (LongMemEval), 57 of 400 (BEAM 100K). |
| Speaker focus | When a question names one speaker, that speaker's lines come first: 1,371 of 1,540 (LoCoMo), 0 of 500 and 0 of 400 on the other two. |
| Time order | As in the earlier LongMemEval and BEAM 100K runs, records are listed oldest first and every search text starts with the time-order line. This run does so for LoCoMo too; the 2026-10-30 run did not. |
| Embeddings | `bge-m3` (ONNX, [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) at revision `5617a9f61b028005a4858fdac845db406aefb181`), served from a rented GPU host through a local embedding endpoint. The second record vector of the earlier runs is off. |
| Reranker | `bge-reranker-v2-m3` (ONNX, [`onnx-community/bge-reranker-v2-m3-ONNX`](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) at revision `6f5ff65298512715a1e669753bc754d2bc8f367b`) on the same host, with a time limit of 120 s where the earlier runs had 2,500 ms. How many searches it reordered was not recorded. |
| Hardware | One rented NVIDIA GeForce RTX 4080 SUPER host in the Netherlands for embeddings and reranker; harness and service ran on the same host. |

- **Development on these questions.** The settings were chosen on the public
  questions of these benchmarks, which also shaped the earlier runs. There is
  no held-out split. For LoCoMo, evidence coverage (the share of questions whose
  annotated evidence stands verbatim in the context; no language model, no
  cost) was measured with the even-numbered conversations used to build and the
  odd-numbered ones to score. The 28 KB setting with date anchoring and speaker
  focus was put together after the odd half had been scored; its two parts and
  their thresholds had been written down before. On the odd half (749
  questions) coverage rose from 86.4 to 90.7 percent with word search and from
  90.1 to 93.3 percent with `bge-m3`, compared with the same budget without
  these two settings.
- **Corrections after scoring.** A second reader found wrong dates written by
  the date anchoring (for example "18 months now" read as a date): 65 items in
  LongMemEval and one each in LoCoMo and BEAM 100K. They were corrected before
  this run and all coverage measurements were repeated; on the unscored half of
  every benchmark these corrections and a change of line layout made earlier
  moved one question in total (BEAM 100K, one fewer covered).
- **Check before paying.** A free stage without a language model froze the
  contexts and counted how often each setting acted. We had written down that
  about 89 percent (speaker focus) and about 38 percent (date anchoring) of
  LoCoMo questions should be affected, and that a count of 0 would stop the run.
  The counts were 89.0 percent (1,371 of 1,540) and 37.5 percent (578 of
  1,540). No other setting was answered and judged in this run.
- **Deviation from our written plan.** The plan for the paid stage (written
  2026-12-26, amended 2026-12-27) named a 28 KB setting without these two
  settings as the main setting. For anything published it required one pass
  followed by two more, with all passes counted. The main setting was replaced
  by this one after the coverage report of 2026-12-27 and before the first paid
  call. The two further passes were not run, so no mean or range is reported;
  the single pass is the reported run.
- **Runs before this one.** Since the previous submission we made further
  complete runs of these question sets with other retrieval settings. They were
  internal measurements, none was submitted and none has public records. The
  scores are copied from our internal notes (full question sets); we did not
  re-check each run's model settings for this pull request. The ones we
  recorded, 2026-12-07 to 2026-12-24:

  | Benchmark | Questions | Scores of the internal runs |
  | --- | ---: | --- |
  | LoCoMo | 1,540 | 88.44, 86.56 |
  | LongMemEval | 500 | 87.00, 89.60, 90.20, 90.40, 88.00 |
  | BEAM 100K | 400 | 71.96, 74.51, 74.76, 75.33 |

  On each benchmark the score reported here is at or above all of them
  (LongMemEval 90.40 is 452 of 500, as in one of the internal runs). The
  [earlier runs](#earlier-runs) below show how much scores moved between runs
  with the same contexts: 90 of 400 BEAM 100K scores, and 29 of 500 LongMemEval
  verdicts between two runs.
- **Uncertainty.** One question is 0.06 points on LoCoMo, 0.2 on LongMemEval
  and 0.25 on BEAM 100K. The binomial standard error is 0.71 points for LoCoMo
  and 1.32 for LongMemEval; the standard error of the BEAM 100K mean is 1.64.
  Each cell is one run; the variation between repeated runs of this setting was
  not measured.
- **Context Tokens** are higher than in the earlier runs (6,673, 4,564 and
  5,189) because each question now gets a context of up to 28 KB.

<a id="earlier-runs"></a>
### Earlier runs (2026-10-30 to 2026-11-14)

These runs stood in the result tables until 2026-12-28 (LoCoMo 90.71,
LongMemEval 89.60, BEAM 100K 73.04). The three sections below are unchanged
except for their heading level; "reported" in them means reported at that time.

#### LoCoMo

Ingestion and search ran from 2026-10-29 22:51 to 2026-10-30
04:48 UTC, answer and judge stages from 04:48 to 05:04 UTC, with OmniMemEval
harness commit
[`f7476c5502115542eca9971195bf8c5ca97b6256`](https://github.com/MemTensor/OmniMemEval/tree/f7476c5502115542eca9971195bf8c5ca97b6256) and
`@cachly-dev/mcp-server` 0.10.218 (cachly-mcp commit
`5ecd1a67ca54391f552841a7c4b0821d788917fe`).

The [public evidence release](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030)
provides the [results archive](https://github.com/cachly-dev/OmniMemEval/releases/download/cachly-locomo-results-20261030/cachly-omnimemeval-locomo-20261030.tar.gz),
whose SHA-256 is `fae88340204ed2a2986252d27bc2f4875b310b4bd05248cce44b695f74cf5045`. It holds the per-question records, stage
status files, answer-token receipts, the run settings, a recompute script and
a `MANIFEST.json` with file hashes. Search, answer and judge each report 1,540
successes and no skipped records; the run was done once.

- **Reranker.** Search asked the cachly API's cross-encoder reranker (model
  `leser-klein-voll`, trained by cachly, not public) to reorder the top 25
  candidates, with a 2,500 ms limit; how many searches it reordered was not
  recorded. A later search of the same stores with it off shared 17.97 of 20
  chunks per question on average (115 contexts identical); the archive lists
  each question. `CACHLY_LESER=off` switches it off.
- **Adapter as run.** The run used a working copy of the harness with this
  adapter. Its client file also carried a local development transport, which
  is off when `CACHLY_AML_URL` is set. The archive's `check_requests.py` shows
  that the 1,812 add and search requests of the run's client and of this
  adapter are identical.
- **Context Tokens** is answer prompt tokens divided by answer calls
  (10,275,728 / 1,540). The pipeline's `grades.json` value (12,760) counts the
  search context before the answer step merges the two identical speaker
  sections.
- **Earlier runs.** Complete runs with earlier configurations scored 85.58
  (one store per speaker), 88.57 (shared store, top-k 14) and 88.70 (top-k
  20). The last changes, photo descriptions and date spans for phrases such as
  "last week", came from reading lost LoCoMo questions; LoCoMo has no separate
  development split. The top-k 14 and top-k 20 runs disagreed on 71
  questions, yet their overall scores differ by 0.13 points.
- **Time order.** This run predates the time order: its service returned
  records in rank order without the `ordnung` field, so its contexts carry no
  time-order line. LoCoMo was not run again with the time order.

#### LongMemEval

The reported cell is the second scored run (r2). Ingestion and search ran on
2026-11-14 from 16:14 to 23:38 UTC in streaming mode (per question: delete,
add, search, delete; eight strands side by side), answer and judge stages
from 23:38 to 23:45 UTC. The service was `aml-service/` as published in
cachly-mcp commit `9ad8c8aee423e096938ae733ca6d213ae3261361` (0.10.253 plus
the time-zone fix below); the files as run are byte-identical to it.

The [public evidence release](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-lme-results-20261114-r2)
provides the [LongMemEval archive](https://github.com/cachly-dev/OmniMemEval/releases/download/cachly-lme-results-20261114-r2/cachly-omnimemeval-lme-20261114-r2.tar.gz),
whose SHA-256 is `b5d38522756227f87b634672a4de9dcede8343a4ad4076aa04dbe78463124a85`.
It holds the per-question records, stage status files, the streaming log of
each strand, answer-token receipts, the run settings, the service files as
run, a recompute script, a request check, the per-question comparison with
r1 and a `MANIFEST.json` with file hashes. Search, answer and judge each
report 500 successes and no skipped records.

- **Why a second run.** The first run (r1, 2026-11-13/14, 89.80, archive
  [`cachly-omnimemeval-lme-20261114.tar.gz`](https://github.com/cachly-dev/OmniMemEval/releases/download/cachly-lme-beam-results-20261114/cachly-omnimemeval-lme-20261114.tar.gz),
  SHA-256 `3b429da8687d6aea0cf6aee6378b3873661aeb9ad148762f0d4d7f77839fb23d`)
  ran with a time-zone fault: the service labels records with the session day
  in UTC but computed the date it adds after "today" or "tonight" in the
  local time of the machine (Europe/Berlin). For sessions late in the UTC day
  the two disagreed; the r1 contexts held 14 such dates. The fault was found
  by comparing r1 question by question with the per-question records of the
  Maasv submission (PR #19): on the 14 temporal-reasoning questions whose
  evidence session falls on the next day in Berlin, r1 had 7 correct and
  Maasv 13; on the other 119 both scored 89.08 %. LongMemEval answers were
  read to find it. The fix (`process.env.TZ = 'UTC'` in the service,
  cachly-dev/cachly PR #1072) changes nothing else. Before r2 started, it was
  written down that r2 replaces r1 whatever its score and that there is no
  third run.
- **Effect of the fix.** r2 has no "today" date that differs from its label
  (0 of 290); the 14 late-evidence temporal questions went from 7 to 11
  correct; the other 435 questions went from 91.49 to 90.34. Overall r2 is
  one question below r1 (89.60 against 89.80). The archive's `compare_r1.py`
  recomputes these numbers from both archives.
- **Run-to-run variation.** 29 questions changed their verdict between r1
  and r2 (14 to correct, 15 to wrong); 7 of them had the same context in both
  runs, so only the answer or the judge changed. The median overlap of the
  two contexts (8-word sequences) is 0.90, so retrieval also varies between
  runs; the cause was not isolated.
- **Other suites.** The BEAM 100K cell ran with the service before the fix;
  none of its 69 "today" dates differs from its label. The LoCoMo cell's
  contexts were checked the same way: none of 1,746 differs.
- **Time order.** The service returns the top 20 records oldest first and
  marks the response, so all 500 contexts start with the time-order line.
- **Embeddings and reranker.** `bge-m3` and `qwen3-embedding:0.6b` on Ollama
  on a rented GPU (vast.ai, RTX 4080, Germany; r1: RTX 4080 SUPER, Czechia),
  reached through a local stand-in for the cachly embedding API. The reranker
  (an int8 ONNX build of cachly's model, not public) ran on a private host;
  how many searches it reordered was not recorded, and no search with it off
  was run.
- **Adapter as run.** `check_requests.py lme` drives the client as run and
  this adapter through the harness's own code for all 500 questions: the
  25,367 requests (23,867 add, 500 search, 1,000 delete) are identical. The
  add count equals the count in the service log.
- **Context Tokens** is answer prompt tokens divided by answer calls
  (2,281,769 / 500). The pipeline's `grades.json` value (4,352) counts the
  search context alone.
- **Earlier attempts.** Besides r1 and r2, a 10-question probe and a first
  full attempt without time order (stopped after 101 questions) were never
  answered or judged. The time order came from BEAM 100K.
- **Uncertainty.** One question is 0.2 points; the binomial standard error of
  a score near 90 % over 500 questions is about 1.35 points.

#### BEAM 100K

Ingestion and search ran on 2026-11-13 from 19:52 to 20:12 UTC, answer and
judge stages from 20:12 to 20:32 UTC, with the same service, embeddings and
reranker as the first LongMemEval run r1, that is before the time-zone fix
(one store per conversation, not streaming).

The [release of r1](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-lme-beam-results-20261114) provides the [BEAM 100K archive](https://github.com/cachly-dev/OmniMemEval/releases/download/cachly-lme-beam-results-20261114/cachly-omnimemeval-beam100k-20261113.tar.gz),
whose SHA-256 is `f32a8f51ac21db15925957b44abc8951625ab87df1864ea24b5ba7c1edbb427b`,
with the same kinds of files and the aggregates of the earlier runs below.
Search, answer and judge each report 400 successes and no skipped records;
`check_requests.py beam` shows that the 490 requests (90 add, 400 search) of
the client as run and of this adapter are identical.

All five complete BEAM 100K runs, on 2026-11-13, with the same models and
top-k 20:

| Run | Configuration | Nugget Score |
| --- | --- | ---: |
| beam-g1 | records in rank order, no time-order line | 70.28 |
| beam-k0 | beam-g1's contexts unchanged; answer and judge again | 70.68 |
| beam-z1 | beam-g1's contexts re-sorted oldest first by a script | 72.52 |
| beam-z2 | as beam-z1, plus the time-order line | 71.94 |
| beam-g2 | time order in the service, new stores and search (reported) | 73.04 |

beam-k0 shows the noise of the answer and judge stages alone: with the same
contexts as beam-g1, 90 of 400 questions got a different score. The time
order was designed after reading the beam-g1 results, whose weakest
dimensions were event ordering (31.07) and knowledge update (52.50). BEAM has
no separate development split, so the gain on BEAM is not an independent
test.
