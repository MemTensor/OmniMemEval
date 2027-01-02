# LongMemEval Results

[Results overview](../results.md) · [Evaluation setup](../results.md#evaluation-setup) ·
[Reproduction notes](../results.md#reproduction-notes) · [中文说明](../results_zh.md)

LongMemEval evaluates long-term interactive memory across sessions. The
OmniMemEval public pipeline uses the cleaned LongMemEval-S data by default.
The `Overall` score is the question-count-weighted mean across all 500
questions; it is not the unweighted mean of the six category percentages.

| Category | Count | Description |
| --- | ---: | --- |
| single-session-user | 70 | User fact extraction from one historical session |
| single-session-assistant | 56 | Assistant-provided information extraction from one historical session |
| single-session-preference | 30 | User preference inference from one historical session |
| temporal-reasoning | 133 | Time-aware reasoning over session timestamps |
| multi-session | 133 | Reasoning over information from multiple sessions |
| knowledge-update | 78 | Selecting the latest valid answer after information changes |

## Reproduced Results

[LCM-X](../lcmx.md#result-provenance), [Maasv](../maasv.md#result-provenance),
[cachly](../cachly.md#result-provenance), [ThreadAtlas](../threadatlas.md#result-provenance),
[CPersona](../cpersona.md#result-provenance), [Excellent](../excellent.md#result-provenance),
[Counterparts](../counterparts.md#longmemeval-s-run-2026-12-28),
[AI-Memory-Book](../aimemorybook.md#result-provenance) and
[Shilu](../shilu.md#result-provenance) rows are contributor-run.
Counterparts uses `claude-opus-5-6` to write its memories, to search a second time and to answer
(high effort, no temperature setting), not the recommended models. It was tuned on 273 of these
500 questions, and earlier development runs had covered all 500. Its Context Tokens leave out the
second search's own model call.
AI-Memory-Book uses a different answer model and prompt (gpt-6.2-sol high),
a larger history budget and a public split used for development.
LCM-X used OpenRouter; its exact dated answer-model revision is unconfirmed.
CPersona used a judge alias without per-call snapshot records and reused calibration
from an earlier store of the same data. Its questions were used for development
or release checks; the score is not a held-out estimate.
See [run notes and limitations](../results.md#contributor-run-notes) before
comparing these rows.

| Backend | Deployment | SS-User | SS-Asst | SS-Pref | Temp. Reas | Multi-S | Know. Upd | Overall | Context Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | cloud | 8.57 | 85.71 | 96.67 | 51.13 | 50.38 | 79.49 | 56.00 | 856 |
| graphiti-zep | local/self-hosted | 94.29 | 100.00 | 86.67 | 74.44 | 67.67 | 79.49 | 79.80 | 117,106 |
| Supermemory | cloud | 87.14 | 41.07 | 65.56 | 68.42 | 60.15 | 71.37 | 66.07 | 6,635 |
| Viking | cloud | 75.24 | 46.43 | 96.67 | 55.39 | 57.89 | 60.26 | 61.07 | 2,291 |
| Cognee | local/self-hosted | 67.14 | 60.71 | 83.33 | 47.37 | 37.59 | 51.28 | 51.80 | 10,305 |
| Letta | cloud | 95.71 | 98.21 | 76.67 | 69.42 | 65.41 | 82.05 | 77.67 | 49,431 |
| Hindsight | local/self-hosted | 82.86 | 14.29 | 96.67 | 82.71 | 71.43 | 78.21 | 72.20 | 29,755 |
| Memori | cloud | 84.14 | 1.79 | 23.33 | 3.76 | 18.80 | 6.41 | 20.80 | 2,779 |
| EverOS | local/self-hosted | 91.43 | 89.29 | 96.67 | 81.95 | 66.17 | 79.49 | 80.40 | 12,379 |
| MemMachine | local/self-hosted | 75.71 | 96.43 | 83.33 | 55.64 | 39.85 | 75.64 | 63.60 | 2,803 |
| mem9 | cloud | 95.71 | 94.64 | 56.67 | 77.44 | 62.41 | 85.90 | 78.00 | 3,805 |
| MemOS | cloud | 100.00 | 100.00 | 100.00 | 89.47 | 78.95 | 84.62 | 89.20 | 4,151 |
| LCM-X | local/self-hosted | 95.71 | 94.64 | 96.67 | 85.71 | 75.19 | 92.31 | 87.00 | 5,164 |
| Maasv | local/self-hosted | 98.57 | 98.21 | 93.33 | 89.47 | 86.47 | 89.74 | 91.20 | 3,999 |
| cachly | local/self-hosted | 100.00 | 98.21 | 93.33 | 88.72 | 84.96 | 87.18 | 90.40 | 6,371 |
| ThreadAtlas | local/self-hosted | 100.00 | 96.43 | 93.33 | 84.21 | 77.44 | 87.18 | 87.00 | 4,351 |
| CPersona | local/self-hosted | 97.14 | 94.64 | 96.67 | 86.47 | 85.71 | 88.46 | 89.60 | 4,262 |
| Excellent | local | 95.71 | 98.21 | 80.00 | 78.95 | 76.69 | 84.62 | 83.80 | 25,247 |
| Counterparts | local/self-hosted | 98.57 | 100.00 | 100.00 | 97.74 | 97.74 | 98.72 | 98.40 | 8,757 |
| AI-Memory-Book | local | 100.00 | 100.00 | 96.67 | 96.24 | 90.23 | 98.72 | 96.00 | 13,381 |
| Shilu | local/self-hosted | 100.00 | 100.00 | 100.00 | 96.24 | 90.98 | 97.44 | 96.20 | 14,720 |

The cachly row is a single contributor run of 2026-12-28 (500 of 500 questions,
no failed or skipped records). Context Tokens is 3,185,547 answer prompt tokens
/ 500 calls, rounded to 6,371. It replaces the run of 2026-11-14 (89.60, 4,564
tokens), which stays documented in
[cachly earlier runs](../cachly.md#earlier-runs). The service build is
published as a versioned binary package with its run configuration (the source
is private); see [Run the 2026-12-28 service](../cachly.md#run-the-2026-12-28-service)
to start it and [cachly 2026-12-28 run](../cachly.md#2026-12-28-run) for the
settings, the tuning history and the records.

The Shilu row is a single contributor run of 2027-01-02 (`v0.5.2@631b1866`,
harness `408cd5bd`, 481/500 correct, 0 failed/skipped, 0 write-time LLM calls,
unmodified upstream prompts) using `gpt-6.3-astra (high)` single-pass answers
via Codex CLI, `Gemini Neon (Medium)` judging, opt-in `128 KiB` wide budget,
and the local `embeddinggemma-2-Q8_0` pure-coordinate sidecar. Rendered Context
Tokens is 7,359,795 (`o200k_base`) / 500 calls = 14,720 (Codex CLI billed
14,624,862 / 500 = 29,250, 39.98% cached); see
[Shilu result provenance](../shilu.md#result-provenance).

## Published Reference Results

These externally reported scores may use different data, models, prompts or
budgets. They are not directly comparable to the reproduced results above.

| Backend | SS-User | SS-Asst | SS-Pref | Temp. Reas | Multi-S | Know. Upd | Overall | Context Tokens | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Mem0 | 98.6 | 98.2 | 96.7 | 93.6 | 88.0 | 97.0 | 94.4 | 6,787 | [mem0.ai research](https://mem0.ai/research) |
| Zep | 94.3 | 96.4 | 90.0 | 90.2 | 83.5 | 93.6 | 90.2 | 4,408 | [getzep research](https://www.getzep.com/research/) |
| Supermemory | 97.0 | 100.0 | 90.0 | 91.0 | 93.0 | 99.0 | 95.0 | - | [Supermemory LongMemBench](https://supermemory.ai/research/longmembench/) |
| Hindsight | - | - | - | - | - | - | 94.6 | - | [Hindsight Benchmarks](https://benchmarks.hindsight.vectorize.io/) |
| EverOS | 97.14 | 85.71 | 93.33 | 77.44 | 73.68 | 89.74 | 83.0 | - | [EverMemOS paper](https://arxiv.org/abs/2601.02163) |
| Backboard.io | 97.1 | 98.2 | 90.0 | 91.7 | 91.7 | 93.6 | 93.4 | - | [Backboard LongMemEval repo](https://github.com/Backboard-io/Backboard-longmemEval-results) |
| CPersona (lite) | 95.71 | 83.93 | 90.00 | 80.45 | 74.44 | 82.05 | 82.20 | 993 | [CPersona run records](https://github.com/Cloto-dev/cpersona-omnimemeval-2.6.11) (this harness at `0b1ea8d`; answers `gpt-4.1-mini-2025-04-14`, judge `gpt-4o-mini`) |
| Hojo MemoryEngine | 98.57 | 78.57 | 83.33 | 78.95 | 68.42 | 88.46 | 80.60 | - | [Hojo evaluation details](../hojo_reference_results.md#longmemeval-s) |
| Alibaba Cloud Tablestore Memory Storage | 98.57 | 100.00 | 96.67 | 90.98 | 84.96 | 97.44 | 92.80 | 3,376 | [Contributor run and score records](../tablestore_reference/README.md#longmemeval-s) (all 500 questions, 13 history turns omitted across 7 cases, `qwen3.8-max` Reader and Judge) |
| ThreadAtlas | 100.00 | 96.43 | 86.67 | 83.46 | 79.70 | 89.74 | 87.40 | 4,332 | [ThreadAtlas run records](https://github.com/jhffmn82/threadatlas/tree/dff7388606c3979c410195e28ce0b59cf4faa97a/omnimemeval) (contributor-run, 500 questions; `gpt-5.6-luna` memory reading and prebuilt sessions from the original dataset; [methodology](../threadatlas.md#version-deployment-and-settings-of-the-reported-runs)) |
| Lingshu Next | 97.14 | 78.57 | 40.00 | 66.92 | 54.89 | 85.90 | 70.60 | 3,840 | [Lingshu Next run records](https://github.com/Chenyueqiao1029/OmniMemEval/tree/ed5bd2003d5a1e39989cba85de95ceeaf17b83dd/artifacts/lingshu-next-longmemeval-s-cleaned-20261204) (contributor-run, 500 cleaned questions; DeepSeek V4 Pro answers, DeepSeek Flash judge) |
| ClickHouse Loom | 97.14 | 100.00 | 100.00 | 96.99 | 91.73 | 100.00 | 96.60 | - | [ClickHouse Loom benchmarks](https://github.com/ClickHouse/loom/blob/adacde2df5880f1ae036360a05b1e3432912a510/docs/benchmarks/results.md#longmemeval-s) (all 500 cleaned questions; end-to-end `memory.ask` with `claude-opus-5-5` strong / `gpt-6-luna` cheap, extraction `gpt-6-luna`, official `gpt-4o-2024-08-06` judge; not a fixed-reader setup; fixed `gpt-5` top-200 external reader 92.00% with 98.6% Recall@30; artifacts in `bench/results/longmemeval_s.csv`) |
| Cortex | 100.00 | 98.21 | 100.00 | 96.99 | 97.74 | 100.00 | 98.40 | - | [Algol score records](../cortex_reference/README.md#longmemeval-s) (all 500 cleaned S questions, used for development, Claude Sonnet reader and Claude Haiku judge) |
