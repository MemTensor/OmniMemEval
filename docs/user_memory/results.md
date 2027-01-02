<a id="benchmark-results"></a>
# User Memory Evaluation Results

[中文版](./results_zh.md) · [Documentation index](../README.md) ·
[Guide](./README.md)

This page provides the cross-benchmark summary and shared evaluation setup.
The linked benchmark pages contain the detailed numeric tables; the Chinese
page provides translated explanations and links to those tables.

This document provides a public result snapshot for OmniMemEval's current
benchmark pipelines. Reproduced Results have a full evaluation workflow that
can be run through this repository's adapter and benchmark pipeline with the
documented configuration. The shared harness does not imply that every row uses
identical models or backend settings.

These results are intended to make comparison and reproduction easier. For each
backend, the adapter and run configuration were prepared according to the
product's public documentation, API reference, and available benchmark guidance.
They are not a claim that every adapter has reached a globally optimal
product-specific configuration. Contributions that improve an adapter's
documented setup or default parameters are welcome.

## Evaluation Setup

The recommended common evaluation configuration is below. Run-specific model,
deployment and endpoint settings, including model-resolution limitations, are
disclosed alongside the results and in the linked backend documentation.

| Component | Recommended configuration |
| --- | --- |
| Benchmarks | LoCoMo, LongMemEval, BEAM, PersonaMem v2, HaluMem |
| Memory service model | `gpt-4.1-mini-2025-04-14` for configurable memory writing or processing |
| Answer model | `gpt-4.1-mini-2025-04-14` |
| Judge model | `gpt-4o-mini-2024-07-18` |
| Primary metric | LLM-as-a-judge accuracy for LoCoMo, LongMemEval, and HaluMem; nugget score for BEAM; rule-matching accuracy for PersonaMem v2 |
| Efficiency metric | Average answer-stage context tokens |

Reproducibility through this repository determines the result category; model
configuration affects comparability. Different memory-writing, answer or judge
models do not by themselves make a run a Published Reference Result. Disclose
the full workflow and settings, and label differences alongside the results.
An additional run using the recommended memory-writing model is optional and
can support comparison with other runs under matching evaluation conditions.
See the [result submission requirements](../../CONTRIBUTING.md#submitting-benchmark-results).

For hosted services, document internal models where known and mark unknown
models as undisclosed. Do not assume the service uses the recommended models.

The reported `Context Tokens` value is the average number of tokens sent to the
answer model per question, including the answer prompt and the retrieved context
rendered by the memory backend. Lower context tokens indicate better token
efficiency when accuracy is comparable.

Rows marked `local/self-hosted` were evaluated through a local or self-hosted
service deployment because the managed cloud service was unavailable,
insufficient for the full run, or not the recommended evaluation route at the
time of testing.

Published Reference Results come from external reports whose full workflow
cannot currently be reproduced through this repository's adapter and pipeline.
They are included as external context and may use
different models, prompts, retrieval settings, context budgets, data versions,
or judge implementations, and should not be treated as directly comparable to
the reproduced OmniMemEval scores.

## Result Summary

| Backend | [LoCoMo](./benchmark_results/locomo.md) | [LongMemEval](./benchmark_results/longmemeval.md) | [BEAM 100K](./benchmark_results/beam.md) | [BEAM 10M](./benchmark_results/beam.md) | [PersonaMem v2](./benchmark_results/personamem-v2.md) | [HaluMem](./benchmark_results/halumem.md) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | 77.68 | 56.00 | 70.41 | 43.33 | 36.76 | 73.64 |
| Zep / Graphiti | 63.83 | 79.80 | 68.70 | 56.11 | 32.34 | 81.71 |
| Supermemory | 73.53 | 66.07 | 65.98 | 52.49 | 39.64 | 52.61 |
| Viking | 69.33 | 61.07 | 70.76 | 58.14 | 30.80 | 77.39 |
| Cognee | 83.48 | 51.80 | 59.30 | 56.02 | 26.46 | 72.60 |
| Letta | 77.12 | 77.67 | 69.22 | 52.30 | 35.12 | 85.43 |
| Hindsight | 81.99 | 72.20 | 70.22 | 59.75 | 37.98 | 83.99 |
| Memori | 41.34 | 20.80 | - | - | 33.16 | 49.38 |
| EverOS | 82.75 | 80.40 | 58.64 | 47.73 | 35.94 | 88.66 |
| MemMachine | 73.90 | 63.60 | 64.80 | 51.90 | 34.14 | 47.02 |
| mem9 | 73.64 | 78.00 | 65.75 | 57.30 | 30.76 | 72.80 |
| MemoryLake | 72.49 | - | - | - | - | - |
| Backboard.io | 22.40 | - | - | - | - | - |
| MemOS | 90.65 | 89.20 | 66.87 | 56.75 | 40.58 | 80.91 |
| LCM-X | 78.83 | 87.00 | 71.84 | 63.32 | 33.96 | 81.68 |
| Maasv | 87.73 | 91.20 | 76.38 | 65.09 | 39.86 | 82.29 |
| cachly | 91.56 | 90.40 | 75.70 | - | - | - |
| ThreadAtlas | 88.90 | 87.00 | 73.12 | - | 36.92 | 83.82 |
| CPersona | 84.03 | 89.60 | - | - | - | - |
| Excellent | - | 83.80 | 75.88 | 62.87 | - | - |
| Counterparts | 95.19 | 98.40 | 76.67 | - | - | 87.91 |
| AI-Memory-Book | 92.14 | 96.00 | 75.90 | 68.29 | 83.06 | 83.76 |
| Shilu | 93.51 | 96.20 | 77.02 | 69.71 | 69.42 | 95.76 |

### Contributor-run notes

These rows were run by contributors. Versions, configurations, evidence and
run history are maintained in the linked backend documentation.

| Backend / run author | Notes and provenance |
| --- | --- |
| [LCM-X](./lcmx.md#result-provenance) / LCM-X maintainers | OpenRouter receipts do not confirm the exact dated answer-model revision or equivalence to direct OpenAI calls; they do not establish a different model either. [BEAM 10M](./lcmx.md#beam-10m-run-2026-10-22) is a separate run. |
| [Maasv](./maasv.md#result-provenance) / Maasv team | Direct OpenAI dated models; self-hosted, closed-source backend. Public records support artifact arithmetic and answer/judge replay. |
| [cachly](./cachly.md#result-provenance) / Heinrich Neb | Run of 2026-12-28, one run per benchmark on harness `f3d8d35` without local changes. OpenAI dated models, reached through a local pass-through service that forwards requests unchanged and caps spending. Service build from a private repository, published as a versioned package of compiled Rust binaries (container image and Linux x86_64 tarball, evaluation licence) with its run configuration and start steps in the backend doc; disclosed benchmark-driven tuning; public `bge-m3` embeddings and `bge-reranker-v2-m3` reranker. Public records support artifact arithmetic; answer and judge were not replayed. These rows replace the runs of 2026-10-30 to 2026-11-14, which stay documented in the backend doc together with the internal runs made since. |
| [ThreadAtlas](./threadatlas.md#result-provenance) / Justin Hoffman | Baseline memory reading uses the dated model, with every session read during the run. LoCoMo uses the latest of three full runs, not their maximum. Earlier reference runs used different memory-reading settings. |
| [Excellent](./excellent.md#result-provenance) / Excellent team | Direct OpenAI dated models; local, closed-source engine with no generative model. Pre-registered runs; BEAM retrieval was developed on the same BEAM sets, with 12 conversations held out from 2026-12-10 and reported separately; ranking was developed on 399 of the 500 LongMemEval-S questions. LongMemEval-S judging resumed after a missing-package crash, with answers unchanged. A BEAM 1M run (no table column) is in the backend doc. Public records support artifact arithmetic and answer/judge replay. An 8,000-token-budget arm is reported in the backend doc. |
| [CPersona](./cpersona.md#result-provenance) / CPersona project (Cloto-dev) | Direct OpenAI models; the judge used the `gpt-4o-mini` alias, observed resolving to the dated model on the run day, without per-call snapshot records. Self-hosted, no generative model in the backend. Run on harness `0b1ea8d` with this adapter as a patch; LongMemEval reused calibration from an earlier store of the same data, and all 500 questions were used for development or release checks. |
| [Counterparts](./counterparts.md#result-provenance) / Mike LaPeter (Counterparts) | Memories are written at `add()` by `claude-opus-5-6` through Claude Code (`claude -p`), the assistant the memory serves, not the recommended `gpt-4.1-mini-2025-04-14`; with that writer our BEAM 100K run scored 72.71 (LoCoMo 87.40; no full HaluMem run). Every session was read during the run, with no store built beforehand. Search makes no generative model call, except on LongMemEval-S. **LongMemEval-S (2026-12-28) uses `claude-opus-5-6` for the memories, for a second search (it reads the first result and may ask up to 3 more questions, once) and for the answers**, at high effort for the last two, through `claude -p`, without the harness's temperature. That setup was tuned on 273 of the 500 questions (268 right in this run); the other 227 (224 right) were not used in that tuning, but our October 2026 development runs had covered all 500. With gpt-4.1-mini answering and one search, the same memories scored 236 to 240 of those 273. **LoCoMo (2026-12-23) is also answered by `claude-opus-5-6` at high effort**, through `claude -p`, without the harness's temperature 0; the same answer model on our 2026-12-10 memories scored the same 95.19, so the gain over the earlier 90.97 is mostly the answer model. BEAM and HaluMem (2026-12-23) used the standard dated answer and judge models through OpenAI directly. BEAM's lead of 0.29 is inside noise, and the same answer model on our 2026-12-10 memories scored 77.29; HaluMem's gain over our earlier 86.79 has a 95% range of -0.21 to +2.47. Run on harness `f231d8c` with this adapter as a patch; one declared run per row, and every reported number is on questions that earlier development runs had seen. Public records support artifact arithmetic and answer/judge replay. |
| [AI-Memory-Book](./aimemorybook.md#result-provenance) / Afloat16 | Local retrieval. Public development splits, different readers, budgets and instructions. LoCoMo and BEAM 10M use gpt-6.2-sol high. The complete BEAM 100K and HaluMem runs use gpt-6.1-terra high. LongMemEval-S uses a custom backend prompt with gpt-6.2-sol high. All five QA tracks use the standard judge messages. PersonaMem v2 uses a [supervised local choice ranker](./aimemorybook.md#personamem-v2) trained on filtered data. It scored 81.22% even with history suppressed. [Run history](./aimemorybook.md#shared-dialogue-selection) |
| [Shilu](./shilu.md#result-provenance) / Shilu maintainers | Local, open-source (GNU AGPL-3.0-only) Rust + SQLite engine (`v0.5.2@631b1866`, harness `408cd5bd`, unmodified upstream prompts) with zero write-time LLM calls. One unified `.env.shilu` across all 6 tracks (11,107/11,107 questions, 0 failed/skipped): opt-in `128 KiB` wide budget (`SHILU_WIDE_BUDGET=1`, `SHILU_MAX_BYTES=131072`) + optional local `embeddinggemma-2-Q8_0` pure-coordinate nav sidecar (`SHILU_NAV_TOP_K=64`, `derived_bytes_to_reader == 0`). Answer model: `gpt-6.3-astra` (`reasoning_effort=high`, single pass via Codex CLI); Judge: `Gemini Neon (Medium)` on the 5 LLM-judged tracks (6,107q) and official deterministic option matching on PersonaMem v2 (5,000q). Not directly comparable to recommended `gpt-4.1-mini` / `gpt-4o-mini` runs. Public records support artifact arithmetic and answer/judge replay. |

A dash (`-`) means that a reproduced result is not included in this snapshot.
For these missing cells, full runs through this repository's pipeline were not
completed because of account/API access, service availability, benchmark support,
or run-cost constraints. Partial runs are not shown as full-benchmark results;
configuration differences in included runs are disclosed alongside their rows.

## LoCoMo

<a id="reproduced-results"></a>
<a id="published-reference-results"></a>

[Scope, metrics and detailed results](./benchmark_results/locomo.md) ·
[Reproduced Results](./benchmark_results/locomo.md#reproduced-results) ·
[Published Reference Results](./benchmark_results/locomo.md#published-reference-results)

## LongMemEval

<a id="reproduced-results-1"></a>
<a id="published-reference-results-1"></a>

[Scope, metrics and detailed results](./benchmark_results/longmemeval.md) ·
[Reproduced Results](./benchmark_results/longmemeval.md#reproduced-results) ·
[Published Reference Results](./benchmark_results/longmemeval.md#published-reference-results)

## BEAM

<a id="reproduced-results-2"></a>
<a id="published-reference-results-2"></a>

[Scope, metrics and detailed results](./benchmark_results/beam.md) ·
[Reproduced Results](./benchmark_results/beam.md#reproduced-results) ·
[Published Reference Results](./benchmark_results/beam.md#published-reference-results)

## PersonaMem v2

<a id="reproduced-results-3"></a>
<a id="published-reference-results-3"></a>

[Scope, metrics and detailed results](./benchmark_results/personamem-v2.md) ·
[Reproduced Results](./benchmark_results/personamem-v2.md#reproduced-results) ·
[Published Reference Results](./benchmark_results/personamem-v2.md#published-reference-results)

## HaluMem

<a id="reproduced-results-4"></a>
<a id="published-reference-results-4"></a>

[Scope, metrics and detailed results](./benchmark_results/halumem.md) ·
[Reproduced Results](./benchmark_results/halumem.md#reproduced-results) ·
[Published Reference Results](./benchmark_results/halumem.md#published-reference-results)

## Reproduction Notes

To reproduce a run, configure one of the templates under `env_examples/`, then
run the corresponding benchmark script:

```bash
./scripts/run_locomo_eval.sh --lib memos --env .env.memos
./scripts/run_lme_eval.sh --lib memos --env .env.memos
./scripts/run_beam_eval.sh --lib memos --env .env.memos
./scripts/run_pmv2_eval.sh --lib memos --env .env.memos
./scripts/run_halumem_eval.sh --lib memos --env .env.memos
```

Replace `memos` with another adapter key to evaluate a different backend under
the same benchmark pipeline. Use `--version <name>` to isolate result
directories and make comparisons explicit.

Result artifacts are written under:

```text
results/locomo/{LIB}-{VERSION}/
results/lme/{LIB}-{VERSION}/
results/beam/{LIB}-{VERSION}/
results/pmv2/{LIB}-{VERSION}/
results/halumem/{LIB}-{VERSION}/
```

Benchmark datasets are downloaded on demand and are not committed to this
repository. See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) for dataset
license information.

## Contributing Results

See the [result submission requirements](../../CONTRIBUTING.md#submitting-benchmark-results)
for required evidence, aggregation details, and the distinction between
Published Reference Results and Reproduced Results.
