# LoCoMo Results

[Results overview](../results.md) · [Evaluation setup](../results.md#evaluation-setup) ·
[Reproduction notes](../results.md#reproduction-notes) · [中文说明](../results_zh.md)

LoCoMo evaluates long-conversation memory with multi-hop, temporal, and
open-domain question answering. The reproduced evaluation excludes category 5
adversarial questions and covers 1,540 questions.

| Category | Count | Description |
| --- | ---: | --- |
| Single-Hop | 841 | Direct fact extraction from one evidence source |
| Multi-Hop | 282 | Reasoning over multiple conversation turns |
| Temporal | 321 | Time-aware retrieval and temporal reasoning |
| Open-Domain | 96 | Open-ended reasoning over multiple pieces of evidence |

## Reproduced Results

[LCM-X](../lcmx.md#result-provenance), [Maasv](../maasv.md#result-provenance),
[cachly](../cachly.md#result-provenance), [ThreadAtlas](../threadatlas.md#result-provenance),
[CPersona](../cpersona.md#result-provenance), [Counterparts](../counterparts.md#result-provenance),
[AI-Memory-Book](../aimemorybook.md#shared-dialogue-selection) and
[Shilu](../shilu.md#result-provenance) rows are contributor-run.
AI-Memory-Book uses gpt-6.2-sol high with separate reader instructions
and speaker-aware retrieval. The first public run scored 90.84 with
gpt-6.1-terra. The new run uses the same four categories.
LCM-X used OpenRouter; its exact dated answer-model revision is unconfirmed.
CPersona requested its judge by alias; the exact snapshot was not recorded per call.
Counterparts uses `claude-opus-5-6` both to write its memories (Claude Code's default effort) and to answer (high effort), not the recommended
`gpt-4.1-mini-2025-04-14`, with the harness's own answer prompt and the standard judge `gpt-4o-mini-2024-07-18`.
Most of its gain over its earlier row (90.97, answered by gpt-4.1-mini) comes from the answer model: see
[LoCoMo run, 2026-12-23](../counterparts.md#locomo-run-2026-12-23).
See [run notes and limitations](../results.md#contributor-run-notes) before
comparing these rows.

| Backend | Deployment | Single-Hop | Multi-Hop | Temporal | Open-Domain | Overall | Context Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | cloud | 81.09 | 76.12 | 77.15 | 54.17 | 77.68 | 17,395 |
| Zep | cloud | 65.36 | 68.79 | 55.56 | 63.54 | 63.83 | 1,862 |
| Supermemory | cloud | 75.39 | 77.07 | 67.60 | 66.67 | 73.53 | 15,238 |
| Viking | cloud | 78.04 | 73.29 | 48.81 | 50.00 | 69.33 | 5,964 |
| Cognee | cloud | 87.99 | 78.84 | 81.83 | 63.19 | 83.48 | 32,532 |
| Letta | cloud | 87.99 | 76.24 | 53.48 | 63.54 | 77.12 | 14,188 |
| Hindsight | cloud | 88.98 | 78.84 | 73.52 | 58.33 | 81.99 | 24,683 |
| Memori | cloud | 47.32 | 44.09 | 22.53 | 43.75 | 41.34 | 8,139 |
| EverOS | cloud | 86.80 | 77.78 | 84.11 | 57.29 | 82.75 | 8,559 |
| MemMachine | local/self-hosted | 83.47 | 53.19 | 71.96 | 57.29 | 73.90 | 2,577 |
| mem9 | cloud | 79.27 | 62.88 | 73.62 | 55.90 | 73.64 | 1,597 |
| MemoryLake | cloud | 70.87 | 75.30 | 79.75 | 54.17 | 72.49 | 5,202 |
| Backboard.io | cloud | 25.09 | 22.34 | 13.40 | 29.17 | 22.40 | 1,198 |
| MemOS | cloud | 93.58 | 89.36 | 89.41 | 72.92 | 90.65 | 2,539 |
| LCM-X | local/self-hosted | 84.30 | 66.31 | 79.75 | 64.58 | 78.83 | 1,659 |
| Maasv | local/self-hosted | 91.80 | 82.98 | 85.98 | 71.88 | 87.73 | 1,551 |
| cachly | local/self-hosted | 95.12 | 87.94 | 89.72 | 77.08 | 91.56 | 7,038 |
| ThreadAtlas | local/self-hosted | 93.22 | 85.11 | 86.29 | 70.83 | 88.90 | 6,213 |
| CPersona | local/self-hosted | 88.70 | 78.01 | 83.18 | 63.54 | 84.03 | 4,441 |
| Counterparts | local/self-hosted | 96.79 | 93.26 | 92.83 | 94.79 | 95.19 | 6,227 |
| AI-Memory-Book | local | 96.08 | 88.65 | 90.03 | 75.00 | 92.14 | 11,060 |
| Shilu | local/self-hosted | 96.67 | 90.43 | 91.90 | 80.21 | 93.51 | 24,937 |

The MemOS row uses the 2026-12-18 cloud run: 1,396/1,540 correct, with no failed
or skipped questions. The [cloud-search update in #37](https://github.com/MemTensor/OmniMemEval/pull/37)
uses a shared top-k of 20 for fact and preference memories, with relativity 0.
Answer/judge calls used an OpenAI-compatible gateway with `gpt-4.1-mini` /
`gpt-4o-mini` aliases; answer usage reported `gpt-4.1-mini-2025-04-14`, while the
judge's dated revision was not recorded. Context Tokens is 3,909,475 answer
prompt tokens / 1,540 calls, rounded to 2,539.

The cachly row is a single contributor run of 2026-12-28 (1,540 of 1,540
questions, no failed or skipped records). Context Tokens is 10,837,916 answer
prompt tokens / 1,540 calls, rounded to 7,038. It replaces the run of
2026-10-30 (90.71, 6,673 tokens), which stays documented in
[cachly earlier runs](../cachly.md#earlier-runs). The service build is
published as a versioned binary package with its run configuration (the source
is private); see [Run the 2026-12-28 service](../cachly.md#run-the-2026-12-28-service)
to start it and [cachly 2026-12-28 run](../cachly.md#2026-12-28-run) for the
settings, the tuning history and the records.

The Shilu row is a single contributor run of 2027-01-02 (`v0.5.2@631b1866`,
harness `408cd5bd`, 1,440/1,540 correct, 0 failed/skipped, 0 write-time LLM
calls, unmodified upstream prompts) using `gpt-6.3-astra (high)` answers via
Codex CLI, `Gemini Neon (Medium)` judging, opt-in `128 KiB` wide budget, and
the local `embeddinggemma-2-Q8_0` pure-coordinate sidecar. Rendered Context
Tokens is 38,403,361 (`o200k_base`) / 1,540 calls = 24,937 (Codex CLI billed
61,038,403 / 1,540 = 39,635, 37.89% cached); see
[Shilu result provenance](../shilu.md#result-provenance).

## Published Reference Results

These externally reported scores may use different data, models, prompts or
budgets. They are not directly comparable to the reproduced results above.

| Backend | Single-Hop | Multi-Hop | Temporal | Open-Domain | Overall | Context Tokens | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Mem0 | 94.6 | 95.4 | 92.5 | 82.3 | 92.5 | 6,956 | [mem0.ai research](https://mem0.ai/research) |
| Zep | 96.4 | 94.0 | 95.6 | 79.2 | 94.7 | 5,760 | [getzep research](https://www.getzep.com/research/) |
| Supermemory | - | - | - | - | 77.1 | - | [Supermemory issue 795](https://github.com/supermemoryai/supermemory/issues/795) |
| Letta | - | - | - | - | 74.0 | - | [Letta benchmark blog](https://www.letta.com/blog/benchmarking-ai-agent-memory) |
| Hindsight | - | - | - | - | 92.0 | - | [Hindsight Benchmarks](https://benchmarks.hindsight.vectorize.io/) |
| Memori | 87.87 | 72.70 | 80.37 | 63.54 | 81.95 | 1,294 | [Memori benchmark](https://memorilabs.ai/docs/memori-cloud/benchmark/results/) |
| EverOS | 96.67 | 91.84 | 89.72 | 76.04 | 93.05 | - | [EverMemOS paper](https://arxiv.org/abs/2601.02163) |
| mem9 | 89.71 | 83.16 | 89.25 | 64.58 | 86.85 | - | [mem9](https://mem9.ai/) |
| MemoryLake | 96.79 | 91.84 | 91.28 | 85.42 | 94.03 | - | [MemoryLake benchmark](https://www.memorylake.ai/products/compare/benchmarks) |
| Backboard.io | 89.36 | 75.00 | 91.90 | 91.20 | 90.00 | - | [Backboard LoCoMo repo](https://github.com/Backboard-io/Backboard-Locomo-Benchmark) |
| past.dev | 95.01 | 93.26 | 93.46 | 75.00 | 93.12 | - | [past.dev benchmarks](https://past.dev/benchmarks) (community-corrected answer keys) |
| CPersona (lite) | 73.84 | 51.06 | 72.59 | 54.17 | 68.18 | 1,485 | [CPersona run records](https://github.com/Cloto-dev/cpersona-omnimemeval-2.6.11) (this harness at `0b1ea8d`; the 1,540-question non-adversarial subset, categories 1–4; answers `gpt-4.1-mini-2025-04-14`, judge `gpt-4o-mini`) |
| Hojo MemoryEngine | 92.98 | 81.91 | 85.36 | 72.92 | 88.12 | - | [Hojo evaluation details: 1,540-question non-adversarial subset](../hojo_reference_results.md#locomo) |
| Alibaba Cloud Tablestore Memory Storage | 93.58 | 80.50 | 86.92 | 68.75 | 88.25 | 2,929 | [Contributor run and score records](../tablestore_reference/README.md#locomo) (1,540 non-adversarial questions, structured memory only, `qwen3.8-max` Reader and Judge) |
| ThreadAtlas | 94.17 | 83.69 | 86.29 | 71.88 | 89.22 | 6,190 | [ThreadAtlas run records](https://github.com/jhffmn82/threadatlas/tree/dff7388606c3979c410195e28ce0b59cf4faa97a/omnimemeval) (contributor-run, 1,540 non-adversarial questions; memory reading uses `gpt-5.6-luna`, not the shared baseline; [methodology](../threadatlas.md#version-deployment-and-settings-of-the-reported-runs)) |
| ClickHouse Loom | 92.98 | 87.94 | 87.54 | 71.88 | 89.61 | - | [ClickHouse Loom benchmarks](https://github.com/ClickHouse/loom/blob/adacde2df5880f1ae036360a05b1e3432912a510/docs/benchmarks/results.md#locomo-conversational-qa) (1,540-question non-adversarial subset, categories 1 to 4; end-to-end `memory.ask` with `claude-opus-5-5` strong / `gpt-6-luna` cheap, extraction `gpt-6-luna`, judge `gpt-4.1`; full 1,986-question set 89.88% including 90.81% on 446 adversarial questions; fixed `gpt-4.1-mini` top-10 external reader 79.74%; artifacts in `bench/results/locomo_qa_ask.csv` and `locomo_qa.csv`) |
| Cortex | 97.74 | 94.68 | 94.08 | 94.79 | 96.23 | - | [Algol score records](../cortex_reference/README.md#locomo) (1,540 non-adversarial questions, categories 1–4, original keys, Claude Opus 5.6 reader and GPT-4o mini judge) |
