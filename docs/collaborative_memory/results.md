# Collaborative Memory Evaluation Results

[中文版](./results_zh.md) · [Documentation index](../README.md)

## TeamStateBench

The *TeamStateBench 测评结果* report (v15, 2026-12-31) gives results for
[15 paper configurations](../../scripts/teamstatebench/configs/memory/presets.json)
and a [separate MemOS run](#supplemental-memos-run). Each configuration
used Codex to produce one delivery per task. The tables report historical
runs. The original per-task verdicts are unavailable here.

### Metrics and coverage

[Executable checks](../../scripts/teamstatebench/docs/evaluation.md#metrics)
measure whether a delivery meets collaboration requirements. Software
functionality tests are separate. For database handoffs, the tool allows
15 SQL queries but a pass requires a correct answer in at most 6.

- **Success rate (SR)** counts tasks passing every applicable check and
  divides by the number of scheduled tasks.
- **Task progress score (PS)** averages each task's fraction of applicable
  checks passed. Passing two of three earns 0 for SR and 2/3 for PS.
  A task with no applicable checks earns 0 for both.

| View | Timelines | Tasks | Cross-user tasks | Checks | Code | Office | Database |
|---|---:|---:|---:|---:|---:|---:|---:|
| Team Handoff | 12 | 85 | 85 | 173 | 15 | 40 | 30 |
| Team Recall | 12 | 60 | 24 | 120 | 16 | 44 | 0 |
| Team Update | 24 | 114 | 63 | 180 | 70 | 44 | 0 |
| Personal Interference | 12 | 60 | 42 | 148 | 60 | 0 | 0 |
| **Distinct total** | 36 | 205 | 151 | 621 | 91 | 84 | 30 |

Code, office and database columns count tasks. Team Update overlaps with
all 60 Team Recall tasks and 54 Personal Interference tasks. Category scores
use only that category's checks. Overall scores merge checks by timeline
and task before counting each delivery once.

### Paper results

Table 3 covers 3,075 deliveries across 36 timelines. Each category cell
shows **SR / PS** on a 0–1 scale. Overall SR uses all 205 distinct tasks.

| Family | Model or method | Team Handoff | Team Recall | Team Update | Personal Interference | Overall SR |
|---|---|---:|---:|---:|---:|---:|
| Long context | Qwen3.8-Flash | 0.01 / 0.04 | 0.00 / 0.05 | 0.00 / 0.04 | 0.18 / 0.27 | 0.01 |
| Long context | GPT-6-Luna | 0.08 / 0.09 | 0.00 / 0.00 | 0.00 / 0.04 | 0.10 / 0.21 | 0.03 |
| Long context | DeepSeek-V4.1-Flash | 0.08 / 0.09 | 0.00 / 0.08 | 0.01 / 0.03 | 0.17 / 0.26 | 0.04 |
| External memory | Mem0 | 0.28 / 0.35 | 0.08 / 0.22 | 0.11 / 0.16 | 0.15 / 0.30 | 0.16 |
| External memory | Letta MemFS | 0.11 / 0.20 | 0.22 / 0.30 | 0.44 / 0.48 | 0.28 / 0.38 | 0.16 |
| External memory | Hindsight | 0.26 / 0.43 | 0.25 / 0.33 | 0.21 / 0.28 | 0.17 / 0.32 | 0.17 |
| External memory | GrepMem | 0.48 / 0.61 | 0.63 / 0.74 | 0.34 / 0.38 | 0.17 / 0.27 | 0.39 |
| External memory | StateMem | 0.28 / 0.37 | 0.32 / 0.40 | 0.60 / 0.60 | 0.53 / 0.62 | 0.37 |
| External memory | EverOS | 0.51 / 0.68 | 0.62 / 0.70 | 0.65 / 0.66 | 0.17 / 0.31 | 0.40 |
| RAG | GraphRAG | 0.31 / 0.37 | 0.25 / 0.34 | 0.18 / 0.23 | 0.22 / 0.37 | 0.20 |
| RAG | Text-Embedding-3-Small | 0.36 / 0.53 | 0.47 / 0.53 | 0.27 / 0.32 | 0.20 / 0.35 | 0.26 |
| RAG | BM25 | 0.64 / 0.70 | 0.47 / 0.51 | 0.20 / 0.24 | 0.22 / 0.34 | 0.38 |
| RAG | MemoRAG | 0.68 / 0.78 | 0.78 / 0.83 | 0.47 / 0.53 | 0.22 / 0.41 | 0.49 |
| Control | No Memory | 0.04 / 0.05 | 0.02 / 0.09 | 0.00 / 0.03 | 0.17 / 0.26 | 0.03 |
| Control | Oracle | 0.92 / 0.92 | 0.95 / 0.96 | 0.92 / 0.92 | 0.95 / 0.95 | 0.94 |

The task model was `deepseek-v4.1-flash-1017` except for the Qwen and GPT
long-context rows. Memory systems used the same DeepSeek model and
`text-embedding-3-small` (1,536 dimensions) where required. The
[paper setups](../../scripts/teamstatebench/docs/reproduction.md) use
method-specific retrieval budgets. The paper lists Mem0 2.2.1, Hindsight
1.3.0, EverOS 1.8.0 and tiktoken 0.14.0. Oracle supplies the applicable
team state directly. For database tasks it supplies the original handoff note.

MemoRAG completed 101 tasks and EverOS completed 82. The paper reports
no statistically significant difference between them under timeline
resampling. Oracle completed 193 tasks.

### Supplemental MemOS run

The report also records a separate run on the same 36 timelines using
MemOS Project Memory `f04a0044` through `/product`, with Codex and
`deepseek-v4.1-flash-1017`. This run used a separate integration outside
the 15 paper presets. Each category shows **SR / PS**.

| Method | Team Handoff | Team Recall | Team Update | Personal Interference | Passed | Overall SR | Overall PS |
|---|---:|---:|---:|---:|---:|---:|---:|
| MemOS Project Memory | 0.58 / 0.75 | 0.73 / 0.75 | 0.61 / 0.64 | 0.43 / 0.58 | 107/205 | 52.20% | 70.98% |

The pass count verifies the rounded SR. Recomputing overall PS requires
task-level checks. The supplemental report omits the breakdowns below.

### Cross-user tasks

Table 6 defines a cross-user task as one whose requester was absent from
the timeline's source sessions. The 151 tasks comprise 85 handoffs and
66 tasks about team conventions. A **joint pass** requires an overall pass
and at least one applicable check in every assigned category.

| Model or method | Passed / 205 | Joint / 205 | Cross-user / 151 | Handoff / 85 | Conventions / 66 | Joint conventions / 66 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash | 2 | 1 | 1 | 1 | 0 | 0 |
| GPT-6-Luna | 7 | 7 | 7 | 7 | 0 | 0 |
| DeepSeek-V4.1-Flash | 9 | 8 | 8 | 7 | 1 | 1 |
| Mem0 | 32 | 29 | 30 | 24 | 6 | 4 |
| Letta MemFS | 33 | 28 | 26 | 9 | 17 | 15 |
| Hindsight | 35 | 32 | 30 | 22 | 8 | 7 |
| GrepMem | 80 | 77 | 45 | 41 | 4 | 3 |
| StateMem | 75 | 64 | 59 | 24 | 35 | 28 |
| EverOS | 82 | 76 | 62 | 43 | 19 | 15 |
| GraphRAG | 42 | 39 | 31 | 26 | 5 | 4 |
| Text-Embedding-3-Small | 54 | 50 | 38 | 31 | 7 | 4 |
| BM25 | 77 | 72 | 62 | 54 | 8 | 5 |
| MemoRAG | 101 | 99 | 77 | 58 | 19 | 18 |
| No Memory | 6 | 3 | 4 | 3 | 1 | 0 |
| Oracle | 193 | 188 | 142 | 78 | 64 | 60 |

### History and token usage

Tables 4 and 17 compare the first scored task on each of 30 timelines.
Each requester was absent from the source sessions. The 120K window
keeps only the most recent history. Full history spans 139K–309K tokens.

Token columns give **thousands of tokens per task**. History measures
the supplied context. Input sums all agent calls, including cached input
and excluding indexing. Five calls lack usage records, so the Qwen 120K,
MemoRAG and StateMem usage figures are lower bounds.

| Model or method | Context | Passed | SR | PS | History | Input | Cached input | Output |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash | 120K | 1/30 | 3.3% | 14.3% | 120.0 | 3,184.8 | 3,032.8 | 22.3 |
| DeepSeek-V4.1-Flash | Full history | 20/30 | 66.7% | 79.2% | 179.5 | 3,429.9 | 3,219.7 | 14.5 |
| Qwen3.8-Flash | 120K | 0/30 | 0.0% | 15.7% | 120.0 | 6,368.4 | 6,165.0 | 24.8 |
| Qwen3.8-Flash | Full history | 20/30 | 66.7% | 83.7% | 179.5 | 5,779.7 | 5,526.4 | 17.6 |
| GPT-6-Luna | 120K | 0/30 | 0.0% | 10.5% | 120.0 | 1,820.6 | 1,475.8 | 8.0 |
| GPT-6-Luna | Full history | 13/30 | 43.3% | 69.1% | 179.5 | 2,521.9 | 2,016.3 | 7.0 |
| MemoRAG | Retrieved | 15/30 | 50.0% | 65.3% | 18.4 | 725.3 | 678.0 | 13.8 |
| BM25 | Retrieved | 14/30 | 46.7% | 65.7% | 3.6 | 884.3 | 849.8 | 19.4 |
| StateMem | Retrieved | 11/30 | 36.7% | 55.3% | 13.1 | 971.2 | 915.8 | 19.6 |
| EverOS | Retrieved | 10/30 | 33.3% | 64.0% | 5.2 | 701.8 | 665.9 | 16.8 |
| Oracle | Team state | 27/30 | 90.0% | 91.1% | 0.3 | 601.5 | 568.1 | 15.3 |

## Contributing results

Include the benchmark and model versions, memory settings, task coverage,
retries, scoring rules and public artifacts needed to recompute the results.
See the [result submission requirements](../../CONTRIBUTING.md#submitting-benchmark-results).
