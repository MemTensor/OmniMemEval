# Collaborative Memory Evaluation Results

[中文版](./results_zh.md) · [Documentation index](../README.md) · [Guide](./README.md)

Choose [TeamStateBench](#teamstatebench) for cross-user tasks or
[CL-Bench](#cl-bench) for Database Exploration. Both sections summarize
historical evaluations.

## TeamStateBench

The *TeamStateBench 测评结果* report (v15, 2026-12-31) gives results for
[15 paper configurations](../../scripts/teamstatebench/configs/memory/presets.json)
and a [separate MemOS run](#supplemental-memos-run). Each configuration
used Codex to produce one delivery per task. The original per-task verdicts are
unavailable here.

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

## CL-Bench

The *CL-bench 测评结果* report (2026-12-30) covers **Database Exploration**
at CL-Bench revision `5f8c50eb`. See the
[evaluation protocol](../../scripts/clbench/METHOD.md).
Seven conditions × two models × five runs × 40 questions yielded 2,800
answers. All conditions used the [same question order](../../scripts/clbench/reference/order.json)
within each run (`seed=42`, `run_index=0…4`). The database schema changed
at question 21.

### Reward and token usage

A correct answer earns 15 points minus the number of SQL queries.
An incorrect answer earns 0. A correct answer after 3 queries earns 12
points. **Reward** is the run total divided by 600. **Accuracy** is the
fraction of answers that were correct regardless of query count.

The answer models were `deepseek-v4.1-flash-1017` and `gpt-6-luna`. Each
model column shows either the mean Reward over five runs or total tokens
in millions (M) across all 200 answers. The harnesses were the official
ICLSystem, Codex 0.154.0 and Claude Code 2.1.333.

| Harness | Memory | DeepSeek Reward | DeepSeek tokens (M) | GPT-6-Luna Reward | GPT-6-Luna tokens (M) |
|---|---|---:|---:|---:|---:|
| ICLSystem | None | 19.33% | 9.82 | 23.50% | 3.13 |
| ICLSystem | MemOS | 37.37% | 18.54 | 43.43% | 8.98 |
| Codex | None | 25.07% | 42.19 | 25.40% | 18.09 |
| Codex | MemOS | 52.10% | 32.52 | 41.90% | 17.70 |
| Claude Code | None | 13.57% | 15.63 | 20.40% | 6.93 |
| Claude Code | Native | 35.70% | 139.68 | 29.80% | 15.26 |
| Claude Code | MemOS | 24.33% | 14.89 | 39.43% | 10.38 |

With equal weight for each harness and model, mean Reward rose from
21.21% with no memory to 39.76% with MemOS (+18.55 percentage points).
This comparison excludes Claude Code's native memory. Against that
condition, MemOS scored 11.37 percentage points lower on DeepSeek and
9.63 percentage points higher on GPT-6-Luna.

Every question started a new conversation. The conditions differed in
what the next question could access.

- **None** carried no history or grading feedback forward.
- **MemOS** retrieved up to 12,000 characters from an isolated project
  space per harness, model and run. MemOS `66f2fb78` stored the question,
  actions, SQL results and grading feedback after each answer. The runner
  flushed the session and waited for completion before proceeding. The
  service used `deepseek-v4.1-flash` for memory generation and `bge-m3`
  for 1,024-dimensional embeddings.
- **Native** prompted Claude Code to read and update its memory files.
  Each subsequent question received the previous verdict, which could include
  the correct answer after a mistake. GPT-6-Luna used a Responses adapter
  for file tools. These differences affect comparisons with MemOS.

### Results by run

Each run column shows Reward. The **±** value is the sample standard
deviation across five runs in percentage points. Each accuracy uses 200
answers.

#### deepseek-v4.1-flash-1017

| Harness | Memory | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean ± SD | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ICLSystem | None | 16.17% | 18.50% | 21.50% | 20.33% | 20.17% | 19.33% ± 2.07 | 50.00% |
| ICLSystem | MemOS | 25.33% | 40.50% | 54.67% | 29.67% | 36.67% | 37.37% ± 11.33 | 64.50% |
| Codex | None | 21.83% | 27.17% | 25.33% | 23.00% | 28.00% | 25.07% ± 2.64 | 66.00% |
| Codex | MemOS | 51.67% | 50.17% | 52.00% | 54.33% | 52.33% | 52.10% ± 1.50 | 77.00% |
| Claude Code | None | 10.17% | 14.83% | 11.83% | 13.67% | 17.33% | 13.57% ± 2.76 | 27.50% |
| Claude Code | Native | 30.67% | 40.67% | 34.83% | 35.17% | 37.17% | 35.70% ± 3.65 | 46.50% |
| Claude Code | MemOS | 26.00% | 20.83% | 30.67% | 24.33% | 19.83% | 24.33% ± 4.34 | 36.00% |

#### gpt-6-luna

| Harness | Memory | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean ± SD | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ICLSystem | None | 22.83% | 23.33% | 22.00% | 21.83% | 27.50% | 23.50% ± 2.32 | 34.00% |
| ICLSystem | MemOS | 44.50% | 35.33% | 48.67% | 44.67% | 44.00% | 43.43% ± 4.90 | 55.00% |
| Codex | None | 27.50% | 29.67% | 26.33% | 22.33% | 21.17% | 25.40% ± 3.56 | 38.00% |
| Codex | MemOS | 40.67% | 35.17% | 44.50% | 46.83% | 42.33% | 41.90% ± 4.42 | 52.50% |
| Claude Code | None | 20.33% | 20.33% | 22.33% | 20.00% | 19.00% | 20.40% ± 1.21 | 35.50% |
| Claude Code | Native | 19.67% | 37.83% | 29.33% | 25.50% | 36.67% | 29.80% ± 7.63 | 39.00% |
| Claude Code | MemOS | 44.67% | 38.50% | 44.67% | 24.83% | 44.50% | 39.43% ± 8.58 | 50.50% |

### Cost and accuracy

Each row pools 400 answers. Average the two models' Rewards within a run,
then take the mean and sample standard deviation (SD, percentage points)
of those five averages. Accuracy, cost and token totals pool both models.

| Harness | Memory | Mean Reward | SD | Accuracy | Est. cost (USD) | Tokens (M) |
|---|---|---:|---:|---:|---:|---:|
| ICLSystem | None | 21.42% | 1.58 | 42.00% | $1.33 | 12.95 |
| ICLSystem | MemOS | 40.40% | 6.59 | 59.75% | $2.71 | 27.51 |
| Codex | None | 25.23% | 2.11 | 52.00% | $6.22 | 60.29 |
| Codex | MemOS | 47.00% | 2.91 | 64.75% | $5.08 | 50.22 |
| Claude Code | None | 16.98% | 1.10 | 31.50% | $2.33 | 22.56 |
| Claude Code | Native | 32.75% | 5.55 | 42.75% | $15.86 | 154.93 |
| Claude Code | MemOS | 31.88% | 5.09 | 43.25% | $2.52 | 25.27 |

The report estimates costs at USD 0.102 per million DeepSeek tokens and
USD 0.106 per million GPT-6-Luna tokens. Memory generation uses the DeepSeek
rate. Embeddings count toward tokens only. Estimates include metered
retries and tool calls, with no separate cache discount.

#### Relative changes from no memory

Each change is `(value / baseline − 1) × 100%` using unrounded
[run totals](../../scripts/clbench/reference/historical.json) for the
same harness and model. A positive change indicates an increase.

| Harness | Memory | Model | Δ Reward | Δ Cost | Δ Tokens |
|---|---|---|---:|---:|---:|
| ICLSystem | MemOS | DeepSeek | +93.28% | +82.28% | +88.88% |
| ICLSystem | MemOS | GPT-6-Luna | +84.82% | +167.42% | +186.64% |
| Codex | MemOS | DeepSeek | +107.85% | −24.31% | −22.93% |
| Codex | MemOS | GPT-6-Luna | +64.96% | −4.96% | −2.16% |
| Claude Code | Native | DeepSeek | +163.14% | +793.79% | +793.79% |
| Claude Code | Native | GPT-6-Luna | +46.08% | +120.03% | +120.03% |
| Claude Code | MemOS | DeepSeek | +79.36% | −7.36% | −4.72% |
| Claude Code | MemOS | GPT-6-Luna | +93.30% | +41.58% | +49.70% |

### Project memory usage

Each row covers five runs. Token counts in millions round independently.
**Drafts/run** counts candidate experiences before merging. **Visible**
is the share of 200 answers where retrieved experience reached the
model's context.

| Harness | Model | Answer (M) | Memory (M) | Embedding (M) | Total (M) | Drafts/run | Visible |
|---|---|---:|---:|---:|---:|---:|---:|
| ICLSystem | DeepSeek | 8.93 | 8.96 | 0.65 | 18.54 | 18.20 | 85.50% |
| ICLSystem | GPT-6-Luna | 3.24 | 5.34 | 0.40 | 8.98 | 8.40 | 79.00% |
| Codex | DeepSeek | 24.52 | 7.42 | 0.58 | 32.52 | 15.20 | 83.50% |
| Codex | GPT-6-Luna | 12.37 | 5.01 | 0.32 | 17.70 | 6.40 | 81.50% |
| Claude Code | DeepSeek | 8.66 | 5.82 | 0.41 | 14.89 | 7.80 | 73.50% |
| Claude Code | GPT-6-Luna | 4.74 | 5.28 | 0.36 | 10.38 | 8.20 | 93.00% |

The report records 321 drafts across 30 project spaces. The 1,200 writes
each produced one Episode. Background topic processing could continue
after the write receipt.

### Coverage and limitations

Claude Code repeatedly accessed memory files in some native runs.
Partway through the evaluation, the team limited file tools to the first
32 requests in each CLI call. The portable runner applies this limit from
the first question. File operations use tokens but leave the SQL budget
unchanged.

| Native memory model | Answers hitting limit | Limit events | Correct | Reward | Est. cost (USD) | Tokens (M) |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | 66/200 | 101 | 93/200 | 35.70% | $14.25 | 139.68 |
| GPT-6-Luna | 0/200 | 0 | 78/200 | 29.80% | $1.62 | 15.26 |

The 66 affected DeepSeek answers accounted for 103.84M tokens, or 74.35%
of that group's usage. The historical totals include 16.93M tokens from
four interrupted attempts.

- **Missing usage.** Codex with GPT-6-Luna lacked usage for 239 successful
  requests (211 without memory, 28 with MemOS). About 2.14M additional server
  tokens lacked space identifiers. Totals and cost estimates may be low.
- **Timeouts and retries.** The tables retain 187 SQL timeouts out of
  15,423 queries. A 10-second timeout used one query. Excluding errors
  and timeouts left 1,053 matched pairs and a reported gain of 18.09
  percentage points. Three model requests failed across two questions.
  Both questions eventually completed.

Run `python bench.py reference` in `scripts/clbench/` to recompute
the seven-row summary from the [70 run totals](../../scripts/clbench/reference/historical.json).
The [validation notes](../../scripts/clbench/VALIDATION.md) describe
which original traces and service logs the package omits. New runs
produce their own measurements.

## Contributing results

Include the benchmark and model versions, memory settings, task coverage,
retries, scoring rules and public artifacts needed to recompute the results.
See the [result submission requirements](../../CONTRIBUTING.md#submitting-benchmark-results).
