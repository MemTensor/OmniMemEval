# Basira User Memory adapter

[中文](./basira_zh.md)

`--lib basira` uses the hosted [Basira Data API v1](https://basira.sawm.io/openapi.json).
Each evaluation user gets a separate service entity within a run. Use a dedicated,
disposable space. Live operations send data to Basira and may consume credits.

## Setup

From the repository root, use a Python 3.11 or 3.12 virtual environment. Install
the optional Python SDK as a single module and verify it before importing it.

```bash
python -m pip install -r requirements-dev.txt 'httpx>=0.27,<1'
mkdir -p .local/basira-sdk
sdk=.local/basira-sdk/basira_client.py
curl -fsSL https://basira.sawm.io/static/sdk/1.3.3/basira_client.py -o "$sdk" &&
  echo "a3d259418016c251c5fd32c2d3dbe775161467141298928b3d66a325025fc889  $sdk" | shasum -a 256 -c - &&
  export PYTHONPATH="$PWD/.local/basira-sdk${PYTHONPATH:+:$PYTHONPATH}"
cp env_examples/.env.basira .env.basira
```

Stop if the checksum fails. Export the same SDK path in every new shell.
Set these values in your private copy of [the template](../../env_examples/.env.basira).

| Setting | Purpose |
| --- | --- |
| `BASIRA_SPACE_ID` | ID of the test space. |
| `BASIRA_API_KEY` | Service key for that space. Use a test principal with `entities:write`, `entities:delete`, `events:write`, `jobs:read` and `memory:recall`. Entity deletion requires an explicit admin grant on the space root. Confirm these rights before starting. |
| `BASIRA_RUN_ID` | Fresh identifier for each run. Keep it unchanged across stages. |
| `BASIRA_STATE_DIR` | Private directory for the SQLite user-to-entity mapping. Defaults to `.local/basira`. All processes in a run must share it through cleanup. |

## Verify the adapter

Offline checks use test doubles and need no credentials.

```bash
python -m pytest -q scripts/tests/unit -k basira
```

For the optional live check, export the settings from your own local file.
The command creates two synthetic users and **deletes test entities**.

```bash
set -a
. ./.env.basira
set +a
python -m scripts.basira_smoke --live
```

The default uses `limit=5`. For native adaptive recall, use a fresh run ID.

```bash
BASIRA_RUN_ID="$(python -c 'import uuid; print(uuid.uuid4().hex)')" python -m scripts.basira_smoke --live --adaptive
```

With `--adaptive`, every read sends `depth="adaptive"` without `limit` or
`max_depth`, including the access check after deletion. The adapter checks
`depth_mode` and all pages of each successful response. Both modes use
`write_assertion` and `declared_revision` to revise A's code, read both users
and delete A before reading B again. A missing code fails the run, even if a
later read succeeds. There is no automatic switch to fixed recall.

### Hosted two-user check

SAWM ran this check on 2026-12-31 07:10:10–07:14:47 UTC using Basira Cloud release
366 (SAWM deployment records), Data API v1, SDK 1.3.1, Python 3.11.14 and
httpx 0.29.0. Each run created two new entities under one service principal.
Both used the same session key and the same fact key. No answer model or
judge was used.

Seven adaptive runs returned all 49 expected values. Four used the default
HTTP settings. Three set the HTTP request header `Connection: close` on
every request. The fixed run returned all seven values. There was no
client-side settling delay after writing the codes. All eight runs finished.

A and B returned parcel labels ORCHID92 and MAPLE73 respectively. Their
initial codes were AMBER17 and COBALT86. After A's explicit revision, A
returned JADE42 and B retained COBALT86. After deleting A, A's read returned
HTTP 403 and B still returned COBALT86. We verified both deletion receipts
in every run. No stale or cross-user test marker appeared.

This checks entity isolation within one account. It does not evaluate
credential isolation, automatic revision detection or a benchmark score.

## Benchmark behavior

For a full [User Memory evaluation](./README.md), install
`requirements_user_memory.txt` and configure the answer and judge settings.
Pass `--lib basira --env .env.basira` to the runner.

- Ingestion writes one document per message via `events_batch`, preserving session
  and time information when provided. It waits up to 300 seconds for all jobs.
  The adapter does no fact extraction or automatic revision assignment.
- Search accepts `top_k` from 1 to 320 and returns current excerpts in service
  order. It checks the space, entity, result count and evidence integrity.
- `delete(user_id)` calls `delete_entity` for the mapped entity only. Keep the
  local mapping private until cleanup succeeds. Removing it does not delete
  hosted data. With no mapping, cleanup is a no-op and produces no receipt. A failed deletion retains the mapping for inspection.

A two-user check does not establish a LongMemEval-S score. Report any full
evaluation separately with its [configuration and artifacts](../../CONTRIBUTING.md#submitting-benchmark-results).
