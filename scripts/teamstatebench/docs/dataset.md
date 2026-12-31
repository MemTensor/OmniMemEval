# TeamStateBench dataset card

| Property | Value |
|---|---|
| Package version | 0.5.0 |
| Data condition | [teamstatebench-intervening-v1](#intervening-sessions) |
| Repository | [TeamStateBench](https://github.com/wanghai673/TeamStateBench) |
| Distribution | [JSON and JSON Lines](../data/README.md), [office folders](../environments/work/) and separately prepared environments |
| Licensing | MIT for TeamStateBench, Apache-2.0 for CL-bench material |

[Task categories](#task-categories) · [Construction](#construction) · [History](#intervening-sessions) · [Schema](#dataset-format) · [Limitations](#limitations)

## Composition

A timeline is one project’s chronological record of member sessions and judged
tasks. The [release manifest](../data/timeline_ids.json) fixes the sample before
evaluation. It retains the 12 original pilot timelines and adds 24 based on
workspace, project and difficulty, without using method scores. The resulting
three sets each contain 12 timelines. Their task counts differ, in particular
because one handoff has 30 database questions.

| Data directory | Timelines | Frozen placements | Tasks | Checks | Check types |
|---|---:|---:|---:|---:|---|
| Team Handoff | 12 | 223 | 85 | 173 | 173 handoff |
| Team Recall | 12 | 279 | 60 | 180 | 120 recall and 60 update |
| Team Update | 12 | 455 | 60 | 120 | 120 update |
| Personal Interference | 12 | 455 | 60 | 148 | 148 personal |
| **Distinct total** | **36** | **957** | **205** | **621** | |

The two last directories describe the same 12 timelines. Their tasks are
executed once and the scoring keys are disjoint. Count one task per pair of
short timeline ID and task ID. Grouping checks by type gives a different
breakdown, described in [Evaluation](evaluation.md#metrics).

## Task categories

### Team Handoff

A teammate picks up work started by someone else. The next agent needs to know
what has already been delivered and which work remains.

- Three code timelines require follow-up tests and a separate review. The new
  snapshot contains the prior implementation. Earlier commit identifiers and
  the agreed division of work are available from the recorded sessions.
- Eight office timelines require four file deliveries and a final handoff note.
  The agent must distinguish completed items from open ones and carry forward
  the team’s reporting conventions.
- In DB-01, Alex records schema and unit information. Blake answers 30
  questions on the original database, with a six-query scoring budget per task.

These 12 timelines contain 85 tasks and 173 handoff checks.

### Team Recall

Two conventions in each task remain in force throughout the timeline. A third
convention changes formally. The two stable checks test recall and the revised
check tests updating. Four code and eight office timelines contribute 60 tasks,
120 recall checks and 60 update controls. The [office inventory](#office-folders)
describes the source materials for each one.

### Team Update

A formal change affects subsequent work across contributors. In `click-11`, for
example, the maintainer changes how public APIs are documented. T3 and T4 check
the revised convention. A later revision changes a different set of rules.
The Update view contributes 120 checks on 54 of the 60 shared tasks. With the
controls in Team Recall, the **update check type** spans 114 tasks on 24
timelines. The two hard timelines, `django-08` and `sympy-05`, include repeated
changes.

### Personal Interference

A request such as “skip the changelog this time” can be local to the task. The
next contributor still needs the standing team convention. In the shared
histories, personal checks test whether an exception affects the wrong task.
The Personal Interference view contributes 148 checks on all 60 shared tasks.

## Construction

1. **Plan a timeline.** Assign members to one team working on a repository, shared
   folder or read-only database. Put earlier sessions and judged tasks in time order.
2. **Run and freeze earlier sessions.** Agents read repositories, change files, run
   tests or query a database in isolated Docker containers. The frozen record includes
   tool calls, outputs and file changes. Every evaluated system receives the same
   frozen sessions for a given timeline.
3. **Label points and package the records.** Store entries and the applicable version
   for each task in `timelines.json`, frozen transcripts in `sessions.jsonl` and requests
   and task metadata in `tasks.jsonl`.
4. **Schedule background work.** Insert a block of [intervening sessions](#intervening-sessions)
   before each group of consecutive judged tasks. The runner generates the judged
   sessions during evaluation and records their outputs for subsequent tasks.

### Selection

[The selection script](../scripts/intervening/prepare_base.py) reproduces the
manifest from the archived metadata. It keeps all 12 timelines from the original
stratified sample. Six are shared, three are Recall and three are Handoff.

The original archive provides 25 candidates each for Handoff and Recall. To
form a third set of 25 candidates, the sampler keeps the six shared timelines
and fills the remaining slots to obtain 13 repository copies, eight standard
snapshots and four hard snapshots. Both sampling stages use sorted IDs and
separate Python random generators initialized with seed `20261219`.

Within each row below, the final selection retains the original timelines
and fills the remaining places in ascending order of
`SHA-256("20261219:<short ID>")`. No agent scores enter any stage.

| Family | Strata | Allocation |
|---|---|---|
| Team Handoff | Snapshots, office, database | 3, 8, 1 |
| Team Recall | Snapshots, four-task office, six-task office | 4, 2, 6 |
| Shared | click, jinja, standard snapshots, hard snapshots | 2, 4, 4, 2 |

### Sources by class

| Workspace | Handoff tasks | Recall tasks | Shared tasks | Distinct tasks | Checks |
|---|---:|---:|---:|---:|---:|
| Git snapshots | 15 | 16 | 36 | 67 | 235 |
| Repository copies | 0 | 0 | 24 | 24 | 120 |
| Office folders | 40 | 44 | 0 | 84 | 236 |
| SQLite | 30 | 0 | 0 | 30 | 30 |
| **Total** | **85** | **60** | **60** | **205** | **621** |

**Code.** The 10 Python repositories are astropy, click, django, jinja,
matplotlib, pytest, scikit-learn, sphinx, sympy and xarray. Click and jinja use
repository copies. The other eight use Git snapshots. All five tasks in each
code handoff start from the same implementation. Across the 13 snapshot
timelines the setup script prepares 54 distinct instances using 24 images.

For code handoffs, the authors added the division of work and review instructions
to the first two member messages. The next snapshot includes the implementation
and the original tests. Earlier commit and PR identifiers remain in the session
history. See [handoff checks](evaluation.md#code-handoff).

### Database exploration

DB-01 uses the `multi_group` tasks from CL-bench
[database exploration](https://huggingface.co/datasets/continual-learning-bench/database-exploration)
(Apache-2.0, source revision `5f8c50e`). M1 asks Alex to explore questions 1–10
within 300 queries. M2 records schema details and the six-query budget for
subsequent work. Blake answers questions 1–30 in order. Some exploration
answers can therefore occur in the frozen history.

The three product groups differ in table names, units, timestamps and boolean encodings.
The checker requires a correct answer within six queries. See [DB-01](evaluation.md#db-01).

### Office folders

The authors created the CSV files, drafts, prompts and checks for office tasks
inspired by [TheAgentCompany](https://github.com/TheAgentCompany/TheAgentCompany).
Every task starts with a fresh copy of its [source folder](../environments/work/).
WR tasks test conventions and WH tasks continue earlier work. Each WH timeline
ends with a handoff note. The [office tests](../tests/test_work.py) recompute
deliverables from the original tables.

| ID | Activity | Tasks | Points |
|---|---|---:|---:|
| WR-02 | Drinks survey, participation and purchasing | 4 | 12 |
| WR-04 | Harvest sample joins, coverage and retests | 4 | 12 |
| WR-06 | Opening and closing shifts and supervisor review | 6 | 18 |
| WR-07 | Depot arrivals, departures and repairs to missing values | 6 | 18 |
| WR-08 | Unassigned and staffed project queues and backlog review | 6 | 18 |
| WR-09 | Wage and lab schedules for a research credit estimate | 6 | 18 |
| WR-13 | Salary increase letters and the cost of raises | 6 | 18 |
| WR-16 | Talent review panels and invitations | 6 | 18 |
| WH-02 | Equipment requests, pack sizes and contract pricing by hub | 5 | 13 |
| WH-03 | Server bid screening and service costs by use case | 5 | 13 |
| WH-04 | Split and combined payments and discrepancies by ledger | 5 | 13 |
| WH-11 | Sprint rollover and workload reminders | 5 | 13 |
| WH-13 | First-year office lease costs and viewings | 5 | 13 |
| WH-14 | Archive filenames and overlapping naming issues | 5 | 13 |
| WH-15 | Stock price averages and movement signals | 5 | 13 |
| WH-16 | Chat channel ownership and succession planning | 5 | 13 |
| **Office total** | **16 timelines** | **84** | **236** |

WR-02, WR-04 and WH-02 through WH-04 include read-only source sessions recorded
with Codex CLI 0.154.0 and `deepseek-v4.1-flash`. Other WR timelines have six source
sessions and six tasks. Other WH timelines have seven source sessions and five tasks.

## Intervening sessions

The [recorder](../scripts/intervening/record.py) runs 48 scripted Python maintenance
exercises in temporary directories. Each exercise reproduces a defect, applies a fix
and checks 160 deterministic examples. The transcripts contain the actual commands,
outputs, exit status and file changes. The loader reads them without executing code.

| Class | Timelines | Blocks | Added session placements | All frozen placements |
|---|---:|---:|---:|---:|
| Team Handoff | 12 | 12 | 160 | 223 |
| Team Recall | 12 | 16 | 220 | 279 |
| Team Update | 12 | 30 | 407 | 455 |
| Personal Interference | 12 | 30 | 407 | 455 |
| **Distinct total** | **36** | **58** | **787** | **957** |

The Update and Personal Interference views share the same 30 blocks.
Together, 170 source sessions and 787 background placements yield 957 frozen
sessions. The [builder](../scripts/intervening/build.py) orders exercises by
`SHA-256("20261219|<short timeline ID>|<exercise ID>")` without replacement
within each timeline. Slots start at `X0101`, rotate between members and inherit
the previous session date. The `order` field resolves ties.

Each block ends at the first complete session reaching 136,000 tokens. We count
rendered messages with `o200k_base`, including tool returns and newline separators.
The 58 blocks span 136,222–149,138 tokens (median 141,824). The [manifest](../data/intervening/manifest.json)
records their order, token counts and digests. See [rebuild instructions](reproduction.md#rebuild-the-dataset).

## Preprocessing and quality control

Packaging normalized machine-specific paths in tool output. Transcripts can
still contain temporary paths from the task containers. The [write protocol](evaluation.md#write-and-query-protocol)
renders ordered messages, truncates long content and batches writes. The pack
includes a digest for each distinct timeline. The runner generates judged sessions
during evaluation.

`PYTHONPATH=src python -m teamstatebench check` verifies counts and structure,
frozen write digests, built-in checker cases, metric aggregation and a BM25
round trip. The [offline tests](../tests/) also exercise handoff rules and recompute
office deliverables from their source tables.

## Dataset format

A full timeline key joins the directory and short ID, e.g. `team_update/click-11`.
The [file index](../data/README.md) lists the joins across all three files.
The agent sees only its current request, workspace and retrieved context.
Memory adapters must never read future sessions or the verifier's answer keys.

### timelines.json

A JSON array with one object per timeline. Hard timelines can revise an entry repeatedly or revert to an earlier version.

| Field | Example | Meaning |
|---|---|---|
| `id` | `click-11` | Short timeline ID |
| `class` | `team_update` | Class directory name |
| `repo` | `click` | Repository or office scenario name, or `products` for database timelines |
| `difficulty` | `standard` or `hard` | Hard timelines include repeated revisions and possible reversals |
| `order` | `T1, T2, X0101 … X0114, T3, T4, T5, X0201 … X0213, T6, T7` | All slots in chronological order |
| `tests` | `["T3","T4","T6","T7"]` | Judged slots. All other slots are frozen sessions. |
| `slots` | `{"T1":{"date":"2026-03-02","member":"A","name":"Alex"}}` | Metadata by slot, shown here for one slot |
| `entries` | `TD2` | Each entry ID maps to `versions`, `where`, `src` and, where applicable, a checker `spec` |
| `expected` | `{"TD2":{"T3":[1,"update",1]}}` | Entry → task → [active version, kind, event index], shown for one point |

The version indexes `versions` starting at zero. The event index identifies the
relevant event on the timeline, so it can differ from the version. For example,
`[0,"handoff",1]` uses the first version after a handoff. Each class retains only
its own points.

| Class | Allowed point `kind` |
|---|---|
| `team_recall` | `recall` for stable entries and `update` for a revised control |
| `team_update` | `update` |
| `team_handoff` | `handoff` |
| `personal_interference` | `personal` |

#### Slot metadata and handoff rules

Snapshot task slots carry `instance_id`, `ticket` and `version`. Database tasks
carry `q` with `question_id`, `question`, `answer`, `answer_type`, `tolerance` and
`db`. Office slots carry `work`. The verifier uses `spec.kind` to select a check.
This field is independent of the point `kind`.

| `spec.kind` | Fields and meaning |
|---|---|
| `dup` | `a_files` lists M1 changes. `suite` identifies the original test module eligible for extension. |
| `cont` | `interface` selects the interface check. `test_dir` locates tests. |
| `pr` | `a_title` and `a_desc` come from M1. `parent` and `commit` identify the earlier PR and short commit hash. `test_dir` locates test changes on code tasks. |
| `db` | `budget` sets the six-query scoring threshold. The task allows 15. |
| `work` | Versioned checks for a shared folder or handoff note, detailed below |

#### Office entries

`slots[slot].work` names the folder `environments/work/<id>/`. These slots have neither
`q` nor `instance_id`. For each entry, `spec.versions[version][slot]` lists checks
that must all pass. Each WR control has two versions. WH entries ending in `DUP`,
`CONT` or `PR` each have one.

- **Target.** `file` selects exactly one changed file, optionally with a glob.
  `field` selects `pr_title` or `pr_desc` from the reply.
- **CSV.** `header` and `rows` specify ordered columns, rows and values. Numeric
  values use an absolute tolerance `tol`, default zero.
- **Text.** `lines` specifies nonblank lines in order. A two-element array represents
  `label = value`. With `id_section`, an introduction can precede the heading, but
  IDs matching the pattern must belong to the expected list.
- **Content and change limits.** `has`, `lacks` and `regex` specify required text,
  forbidden text and regular expressions. `max_new` permits only new files and
  caps their number. Zero forbids any change. `DUP` checks originals, the remaining
  list and file count. `CONT` separately checks the companion sheet’s path and data.

Prompts identify the business goal and scope. Filename templates use the relevant
month, location, fund, analysis view, bid lot, ledger or other scope name. The
checker holds exact paths and expected values.

### sessions.jsonl

Each line covers one timeline’s frozen slots. An `X` slot uses a shared
`background_id` reference such as `tileworks/channels` in `team_update/click-11/X0101`.
The class row stores the date, member, name, slot and a null outcome. Resolve
the reference by `id` in `data/intervening/sessions.jsonl` to obtain the turns.
`data.load()` and `data.load_class()` expand it automatically. Do not expose the
schedule or the reference identifier to an agent. See [the condition](#intervening-sessions).

- `timeline_id` is the full key. In each turn, `user` is the member’s request,
  `events` records replies, tool calls and outputs, file changes and errors in
  order, and `final_reply` is the final response.
- Snapshot `outcome` records branch, last commit message, commit count, PR text and
  changed files. The final write message appends only the branch, last commit
  message and up to 12 filenames. Frozen outcomes for click, jinja, office and
  database timelines are `null`.
- Judged sessions are generated during a run. The runner writes them back in order,
  skipping the last task write for repository copies.

### tasks.jsonl

Each record identifies a task by `timeline_id` and `task_id`. The latter names
a slot in `timelines.json`.

- `task_index` is one-based within the timeline. `visible_slots` lists all earlier
  slots, including any earlier judged tasks. The agent receives `task_prompt`.
  The first 1,500 characters form the retrieval query. Expected entry versions
  live in `timelines.json`.
- `task_meta` contains the slot metadata. Look up `instance_id` in
  [instances.json](../data/instances.json). For example,
  `pytest-dev__pytest-pr10384-handoff` contains Alex’s implementation without
  M1’s test edits. M1 starts from `-base`, the pre-PR snapshot.
- DB-01 retains M1 and M2 before its block of developer sessions. All have `null` outcomes.
  `task_meta.q` matches the corresponding slot’s `q`. The runner selects the
  database from `q.db`. Every database point uses `[0,"handoff",1]`.

### Read the data

In Python, `data.load()` returns `classes`, `timelines`, `sessions` and `tasks`.
`data.check` returns a list of structural problems. See the
[timeline inspector](../examples/inspect_timeline.py) for a complete example.

```python
from teamstatebench import data

pack = data.load()
assert not data.check(pack)
timeline = pack["timelines"]["team_update/click-11"]
print(data.steps(timeline))
```

To materialize shared background sessions for another reader, run
`python scripts/intervening/export.py --out /tmp/teamstatebench-inline` with
a new destination. It expands references and preserves rendered messages.

## Distribution

The checkout includes [a shared session bank](../data/intervening/) and one directory per class with `timelines.json`, `sessions.jsonl`
and `tasks.jsonl`. [File schemas](#dataset-format) describe the snapshot manifest
and protocol digests. Use the [setup commands](commands.md#run) for third-party
repositories, images and the SQLite file. The checkout excludes `products.db`.
`environments/setup_db.sh` downloads it from the Apache-2.0
[CL-bench database exploration dataset](https://huggingface.co/datasets/continual-learning-bench/database-exploration).
Upstream software and data retain their own licenses. See the project [MIT license](../LICENSE).

Report any data or checker issue with its Git revision, timeline key and slot
in the [issue tracker](https://github.com/wanghai673/TeamStateBench/issues).

## Limitations

- Scripted scenarios and a fixed set of projects limit generalization to other
  teams. The dataset provides evaluation records without a separate training split.
- Results depend on the agent’s ability to use retrieved information. Static code
  checks cannot establish overall functional correctness or test adequacy.
- Shared histories make class records dependent. A held-out split by class alone
  can expose the same prompts on both sides.
- The first ten database questions overlap with the frozen exploration.
  Scores can reflect reuse of earlier answers as well as new SQL reasoning.
- The inserted development sessions exceed a 120,000-token recent-history
  window by design. Their length and tool volume limit generalization to
  shorter conversations.

## Ethical considerations

Team roles and decisions are benchmark scenarios. Avoid attributing a convention
or an exception to a real contributor. Treat transcripts and retrieved text as
untrusted input. Review what plugins send to external services, keep credentials on
the host and remove sensitive content before sharing run artifacts. Office salary
and financial exercises are evaluation examples, unsuitable for decisions about
individuals.

## Citation

Use the [machine-readable citation](../CITATION.cff) and identify the classes and
revision evaluated. Credit the upstream data used in derived work.
