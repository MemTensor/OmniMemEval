# Dataset files

Each directory holds one class. Counts refer to scheduled tasks and points before
the verifier checks whether an entry applies.

| Directory | Timelines | Frozen placements | Judged tasks | Checks |
|---|---:|---:|---:|---:|
| [team_handoff](team_handoff/) | 12 | 223 | 85 | 173 |
| [team_recall](team_recall/) | 12 | 279 | 60 | 180 |
| [team_update](team_update/) | 12 | 455 | 60 | 120 |
| [personal_interference](personal_interference/) | 12 | 455 | 60 | 148 |
| **Distinct total** | **36** | **957** | **205** | **621** |

[The manifest](timeline_ids.json) lists the IDs in each directory. The two
shared views give 48 class records and 265 task records. Use
`data.execution_timelines(data.load())` to obtain the 36 executable timelines.
It verifies identical inputs and combines the scoring keys for the 60 shared
tasks. There are 170 original frozen sessions and 787 placements of unrelated
development sessions.

The [intervening-history condition](../docs/dataset.md#intervening-sessions) adds the shared
transcripts in [intervening/sessions.jsonl](intervening/sessions.jsonl) and a
[manifest](intervening/manifest.json). A frozen slot containing `background_id`
references a transcript by `id`. Use `teamstatebench.data.load` to expand it
before replay. It is a normal history write with no score or workspace changes.

| File in each class | Record | Key fields |
|---|---|---|
| `timelines.json` | Array of timelines | `id`, `class`, `repo`, `difficulty`, `order`, `tests`, `slots`, `entries`, `expected` |
| `sessions.jsonl` | One line per timeline | `timeline_id`, `repo`, `slots` containing frozen turns and outcomes |
| `tasks.jsonl` | One line per judged task | `id`, `timeline_id`, `task_id`, `tasks_in_timeline`, `visible_slots`, `task_prompt`, `task_meta` |

Join on `timeline_id = <class>/<id>`. For example, `team_update/click-11/T3` belongs
to `team_update/click-11`. [instances.json](instances.json) maps snapshot IDs to
repositories, base commits and images. [protocol_digest.json](protocol_digest.json)
records frozen write counts, character counts and SHA-256 digests by short timeline ID.
Office CSVs and Markdown files live in [environments/work](../environments/work/).

Use `PYTHONPATH=src python -m teamstatebench info` from the checkout root to inspect
counts. Answer keys in `expected` and database records are for the verifier only.
See the [schema](../docs/dataset.md#dataset-format) and [dataset card](../docs/dataset.md).
