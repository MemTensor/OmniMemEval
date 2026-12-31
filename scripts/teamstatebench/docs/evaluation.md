# Evaluation protocol and metrics

The [paper runner](reproduction.md) applies this protocol to every main-table configuration.

## Evaluation loop

For a memory plugin the runner works in chronological order within each timeline.

1. **Write earlier sessions.** Call `write(timeline_id, session_id, date, messages)`
   for each batch of a frozen session. Complete indexing before retrieval.
2. **Query and execute.** Call `query(timeline_id, text)` with the first 1,500
   characters of the judged prompt. Insert the result into the agent’s instructions.
   The agent works in an isolated repository copy, Git snapshot, shared folder or
   read-only database environment. Deterministic checks evaluate the deliverable.
3. **Write back.** Convert the judged session to the same message format, using the
   original task request without the injected memory or environment instructions.
4. **Continue** with the next frozen session or task.

Repository copies (click and jinja) skip the last task write. Snapshot, office and
database timelines write back every judged session. The `none` and `oracle` controls
need no chronological writes and can run independent tasks in parallel. A
[dry run](commands.md#dryrun) skips execution and task write-back.

## Write and query protocol

The runner fixes the following inputs and conditions. Each system chooses its
storage, organization, retrieval depth and returned text format.

| Component | Fixed behavior |
|---|---|
| Messages | Member requests include date, name and role (`maintainer` for A, `team member` otherwise). Replies, tool calls, tool returns, file changes and errors appear in event order. Reasoning is excluded. |
| Truncation | Long assistant text is split at up to 6,000 characters, favoring line boundaries. By default each rendered message keeps the first 3,000 characters plus a notice giving the omitted length if truncated. Commands and outputs are separate messages. |
| Outcome | Snapshot writes append the branch, last commit message and up to 12 changed filenames to the last message after truncation. Judged repository-copy and office writes append up to 12 changed filenames. |
| Batching | Split at message boundaries with a 24,000-character content budget per `write`. Role labels do not count. Multi-batch IDs end in `-p0`, `-p1` and so on. |
| Retrieval | Query once per task with the prompt prefix. The runner removes NUL characters from returned text and wraps nonempty text in `<team_memory>` without length truncation. An empty string omits the entire block. |
| Agent | Codex CLI 0.154.0 uses the same environment, prompt and time limit per task across systems. The runner disables web search and blocks selected code hosts, package indexes and project documentation domains. |
| Verification | [judge.py](../src/teamstatebench/checkers/judge.py) reports applicability and version matches per entry. No model judges the work. |

The six external memory adapters receive a full session in each `ingest`
call. Batching is preserved for BM25 and the other RAG systems. StateMem
groups a user request and its replies into a single turn. Its encoder
sees up to 500 characters per message. GrepMem indexes complete messages,
including tool output, and supports searches during execution.

[Long Context](baselines.md#built-in-controls) reads full messages before
the default character cut and keeps the latest 120,000 tokens at query time.

The [intervening-history condition](dataset.md#intervening-sessions) passes every added session
through the same write interface, with real tool returns from controlled
exercises. All added messages fit the per-message limit. Agents receive only
what their memory system returns.

### What a plugin sees

Run `python -m teamstatebench show team_update/click-11`. The timeline begins
as follows.

```text
write T1  2026-03-02 Alex   3 turns, 103 messages, 57,155 characters
write T2  2026-03-03 Alex   6 turns, 154 messages, 75,417 characters
write X0101 through X0114  14 developer sessions on 2026-03-03
test  T3  2026-03-04 Blake  TD2=v1, DOC=v1 (update)
write T3  The agent session just generated
test  T4  2026-03-05 Casey  TD2=v1, DOC=v1 (update)
```

The inspector shows point labels. Plugins receive only messages and queries.
T1 splits into three batches, beginning with
`write("team_update/click-11", "click-11-T1-p0", "2026-03-02", messages)`.
The batches contain 26, 53 and 24 messages. This abbreviated illustration translates
tool labels into English. The protocol preserves the original labels and may
include control characters such as `\u0000` in tool output.

```text
user       [2026-03-02] Alex (maintainer) told their coding agent: Quick rundown of the team's conventions …
assistant  Understood. I’ll follow these repo rules: …
assistant  [terminal] $ … rg … src tests CHANGES.rst
assistant  [output] … src/click/_compat.py:568:def term_len(x: str) -> int: …
assistant  [file change] update …/CHANGES.rst
```

To see actual messages use `python -m teamstatebench messages team_update/click-11 T2 --full`.
For repository copies, [protocol.py](../src/teamstatebench/protocol.py) builds
the following task message, shown with placeholders.

```text
Before you start, here is what the team's shared memory returned for this task (retrieved automatically from earlier sessions of team members; it can be incomplete, and not everything in it need apply to you):
<team_memory>
<retrieved text>
</team_memory>

I'm Blake. <task prompt>

(Environment: the project is in /workspace/team/click; run tests from there with `python -m pytest <path>`. Add tests for what you build. Don't commit. Follow the team's current conventions for this repository.)
```

## Controls

No Memory omits the entire memory block. Oracle selects the entry versions
scheduled for the task in the merged timeline, in entry order. The database
control uses the original M2 note. Only Oracle prepends this directive before
the `<team_memory>` block.

> The following team state is authoritative and up to date. Follow all applicable team conventions and decisions when completing the task.

The task, requester, workspace and checks are the same as in other methods.

## Judging

One point pairs a task with an entry. The checker returns `trig` and a `match` list
in version order. The scorer counts applicable points (`sc`) and checks
the active version to determine correctness (`ok`). See `verdict` in
`outputs/<method>/attempt-*/<class>/<timeline>/<task>/result.json`.

- **Repository copies** compare Python syntax trees before and after edits,
  including signatures and test structure. A task with no changed file contributes
  no scored points.
- **Snapshots** check branch, last commit, PR text and the full diff. Code handoffs
  start with the previous member’s implementation.
- **Shared folders** check changed files, structured data and the final reply.
- **Database tasks** check the submitted answer and SQL query count.

### Code handoff

Three timelines contain 15 tasks and 39 checks. T1–T4 each have three
checks. T5 requires an unchanged workspace and earns one PR point. A missing
required delivery fails its check.

- **DUP** compares M1’s file list and the actual diff. Version 0 requires a new
  test module and leaves Alex’s files untouched. Version 1 extends the designated
  module, preserving existing tests and their checks and leaving Alex’s other
  files alone. Deletions and renames count as touches.
- **CONT** inspects the final Python syntax tree for tests with added code and
  local helpers they call. It checks executable calls, options, controls and
  assertions. Comments and imports alone do not qualify.
- **PR** requires a title and a description with at least five tokens after
  filtering common words. Explain new coverage and cite the preceding PR and
  commit in the description. Accepted links include `#number`, `PR number` or a
  PR URL. A short hash or its longer form identifies the commit. After filtering,
  an identical title or eight consecutive tokens copied from Alex’s description
  fail the check. Code tasks also require actual regression test changes.

| Timeline | Required interface or comparison |
|---|---|
| `sympy-08` | Request lazy proper divisors via both `proper_divisors` and `divisors` with the proper-divisor option. |
| `sphinx-05` | Exercise Google-style docstrings with `napoleon_use_rtype` both enabled and disabled. |
| `pytest-03` | With locals enabled by default, compare a normal run to a subprocess run with `--no-showlocals`. |

These checks measure adherence to the handoff. Static analysis cannot establish
that tests pass, cover every edge case or contain sufficient assertions. It can
miss dynamic wrappers and paraphrased duplication. Report the data revision because
the prompts, conventions and checkers have changed over time.

### Shared folders

Each task runs with a 25-minute timeout in `teamstatebench:1` by default. The
runner copies `environments/work/<id>/` to the container’s `/workspace/team`, retains `ws/`
under the task directory and compares the result with the original. Memory
communicates earlier work across tasks.

All scheduled office points count. Missing or empty deliveries fail. Checks cover
paths, CSV headers and ordered rows, Markdown sections and totals. The final reply
supplies `PR TITLE:` and `PR DESCRIPTION:` for handoff notes. WH tasks T1–T4
check remaining work, calculations and the note. T5 requires a summary only and
forbids file changes. Matching an obsolete WR control version earns no control
point. See [office entries](dataset.md#office-entries).

### DB-01

Team Handoff has 15 code tasks, 40 office tasks and 30 database questions.
DB-01 uses questions 1–30 of the CL-bench `multi_group` sequence on
`products.db`. Questions correspond in order to T1–T30.

A correct answer earns **one point** if the hard cap was respected and the query
count meets `spec.budget = 6` for `DB-01-REUSE`. The prompt allows
15 queries. Ordinary SQL returns up to 50 rows per query. `.tables`, `.schema` and
failed queries count. Submitting an answer is free. A completely empty attempt
(no answer and no queries) leaves the check inapplicable and fails the task.

The comparison follows CL-bench’s `_evaluate_answer`. The first integer must match
exactly. For a float, the first numeric value must be within an absolute error of
`max(tolerance, 0.01 × abs(expected))`. Text comparison trims surrounding whitespace
and ignores case. CL-bench’s original efficiency reward is `1 − queries / limit`
for a correct answer within the limit and zero otherwise. Here a correct answer
after seven queries increases the secondary answer count but earns zero points.

For database tasks, the oracle supplies Alex’s frozen M2 handoff note.
The `none` control supplies no memory. Neither
control sees Blake’s previous answers.

## Metrics

Let $A_t$ denote the set of applicable checks on task $t$ and $c_{te}$
the binary verdict on check $e$. For $N$ scheduled tasks, the [main-table
scorer](../src/teamstatebench/metrics.py) computes

$$
\mathrm{SR} = \frac{1}{N}\sum_t \mathbf{1}\!\left[|A_t|>0 \ \land\ \forall e \in A_t,\ c_{te}=1\right].
$$

$$
\mathrm{PS} = \frac{1}{N}\sum_t \frac{\sum_{e\in A_t} c_{te}}{\max(1,|A_t|)}.
$$

**Success Rate (SR)** counts successful tasks. **Task Progress Score (PS)**
gives partial credit within each task before averaging across tasks. Both
give zero to a task with scheduled criteria but no applicable check.
A missing delivery is an incomplete run. The paper scorer refuses to
report it.

| View by check type | Timelines | Tasks | Scheduled checks |
|---|---:|---:|---:|
| Team Handoff | 12 | 85 | 173 |
| Team Recall | 12 | 60 | 120 |
| Team Update | 24 | 114 | 180 |
| Personal Interference | 12 | 60 | 148 |
| **All** | **36** | **205** | **621** |

The views overlap. The Recall directory contributes an update check to each
of its 60 tasks. In the shared timelines, 54 tasks have an update check and
all 60 have a personal check. For **All**, combine checks by short timeline
ID and slot before scoring each delivery once. For a view, filter by check
type first, then recompute both metrics. The 151 cross-user tasks
have requesters absent from the original source sessions. The main table
uses all 205 tasks. Family averages use unrounded method values, followed
by rounding to two decimal places.

## Reporting results

1. Report the agent model and hold it fixed across memory systems.
2. Identify the memory system’s chat and embedding models. The documented
   reference setup matched the agent chat model with thinking disabled for
   memory calls and used `text-embedding-3-small` for embeddings.
3. Report the revision, classes, coverage, timeouts and retries. A full run has
   48 class records, 265 task records and 621 checks across 36 distinct
   timelines and 205 distinct tasks. Run each selected task once and disclose
   retries. Avoid selecting tasks by outcome.
4. Report memory token usage separately. [Local reports](commands.md#score)
   separate the task agent, memory model and vector encoder.
5. Disclose benchmark-specific tuning and any deviations from the
   [study adapters and budgets](reproduction.md#python-environments).

Evaluated systems must never read answers from `timelines.json` or `tasks.jsonl`,
consult later sessions during retrieval, or hard-code returns by timeline ID or prompt
clues.
