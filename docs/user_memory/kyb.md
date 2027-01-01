# KYB User Memory adapter

[中文](./kyb_zh.md)

The `kyb` adapter targets the self-hosted HTTP API of
[KYB](https://github.com/alex09x/kyb) 0.10.10 (MIT). The live smoke test below
passed on 2026-12-22.
No benchmark scores are submitted with this integration.

## Setup

Install `requirements_user_memory.txt` for evaluations or `requirements-dev.txt`
for offline tests in a Python 3.11 or 3.12 virtual environment. The adapter uses
the existing `requests` dependency and needs no KYB Python SDK.

Start KYB 0.10.10 using its upstream deployment instructions, with a **new,
disposable benchmark data directory and a separate server instance**. Do not
point the harness at a personal or production knowledge store. Copy the template:

```bash
cp env_examples/.env.kyb .env.kyb
```

Fill in the dedicated endpoint and, for an authenticated server, a write-role
token. Fill in the answer and judge credentials before evaluations. Enable
`KYB_ALLOW_DELETE=true` only for the disposable instance: runners may call
user cleanup before ingestion. The shipped template disables deletion and
leaves the endpoint blank, so it cannot silently use a local production server.

## Configuration and behavior

| Setting | Default | Meaning |
| --- | --- | --- |
| `KYB_BASE_URL` | required | Explicit HTTP(S) endpoint; no URL credentials, query or fragment |
| `KYB_API_TOKEN` | empty | Bearer token; empty only for a server without authentication |
| `KYB_CHUNK_CHARS` | `1500` | Maximum body characters per entry; minimum `200` |
| `KYB_QPS` | `0` | Client request cap; `0` disables throttling |
| `KYB_TIMEOUT` | `60` | Timeout in seconds per HTTP request |
| `KYB_ALLOW_DELETE` | `false` | Explicit opt-in to user-scoped retraction |
| `KYB_DELETE_MAX_PAGES` | `100` | Cleanup bound; up to 200 entries per page plus a final probe |
| `TOPK` | `20` in template | Retrieval count passed by the runner |
| `LLM_WORKERS` | `10` in template | Runner concurrency |
| `ANSWER_MODEL` / `ANSWER_BASE_URL` / `ANSWER_API_KEY` | template: `gpt-4.1-mini`, OpenAI endpoint, placeholder | Answer generation |
| `EVAL_MODEL` / `EVAL_BASE_URL` / `EVAL_API_KEY` | template: `gpt-4o-mini`, OpenAI endpoint, placeholder | Judge scoring |

These answer and judge models are template choices, not adapter model calls.
KYB stores role-labelled raw text without extraction, summarization or an
adapter-side language model. Short turns are packed together; oversized turns
are split without dropping characters. The first available `chat_time` supplies
the title and ISO `event_date`; session keys contribute to deterministic entry
keys. Repeating the same batch targets the same keys. A failed multi-entry write
can leave a partial batch; it is not a transaction.

Search uses `GET /search` with `q`, the user's exact tag, `limit` and
`deadlines=false`, returning title/body strings in server order. Every user ID
maps to `omni-` plus 24 hex characters of its exact SHA-256 digest. Case and
whitespace remain significant. Responses with foreign key prefixes or conflicting
tags fail closed. Tags are filters, **not authorization boundaries**; API tokens
can access other users' entries. Use separate instances for untrusted tenants.

Retrieval uses the server's lexical index and its semantic capabilities when
configured; the adapter neither selects nor installs an embedding model. Record
the server model identifier, revision and retrieval configuration for every live
run, or state that the run is lexical-only. English benchmark inputs are stored
unchanged. English semantic retrieval depends on the server model's English
support; this adapter adds no translation. Raw-turn retrieval and different
server/model settings can affect comparisons with extraction-based adapters.

## Cleanup and failures

`delete(user_id)` enumerates empty-query searches for that user's tag and calls
`DELETE /knowledge/{key}` only for matching adapter-owned keys. It validates a
whole page before deletion, rejects unsafe keys and repeated pages, and stops at
the configured page bound. Errors may leave partial cleanup; investigate before
rerunning. Deleting user A must leave user B searchable.

Retraction removes entries from current reads but **retains text in KYB's Git
history**. For physical disposal, stop the dedicated server and remove only its
disposable data directory using the deployment's teardown procedure. Never
remove a shared store or rewrite production history through this adapter.

HTTP failures, transport errors, malformed JSON and invalid hit schemas raise
exceptions. There are no automatic adapter retries and no response-body or auth
logging. Investigate failures with sanitized metadata rather than saving private
responses. After a partial write, retrying the identical batch reuses its keys.
`await_indexing()` checks server-wide `vectors_pending` and raises on timeout;
other users' vector work can delay it. Each request retains `KYB_TIMEOUT` even
when the indexing polling deadline is shorter.

## Verification

Offline checks use only synthetic data:

```bash
python -m pytest -q scripts/tests/unit/test_kyb_client.py scripts/tests/unit/test_search_helpers.py
python scripts/check_doc_links.py
```

Before publishing live results, use the disposable instance and record the KYB
version, harness commit, sanitized configuration, server model and date. With
`KybClient`, add `[{"role": "user", "content": "The synthetic kite is blue"}]`
for `smoke-a` and a different synthetic fact for `smoke-b`; search each ID,
repeat a write to check key reuse, retract `smoke-a`, and verify `smoke-b`
remains searchable. Include a long synthetic turn and check indexing completion.
Do not treat this bounded smoke as a full evaluation. Once verified, a full
LoCoMo run uses:

```bash
bash scripts/run_locomo_eval.sh --lib kyb --env .env.kyb
```

### Recorded live smoke

The adapter was tested against OmniMemEval at `f3d8d35c` on 2026-12-22
on Linux ARM64 with Python 3.12. The official KYB 0.10.10 server ran on loopback
with an empty temporary store and no authentication in this isolated instance.
It used BGE base English v1.5 int8 (`Xenova/bge-base-en-v1.5`, revision
`4d6cd88e18e51a5e020c2c305726d76ada9c03cf`), `KYB_ALLOW_DELETE=true`, and
`KYB_CHUNK_CHARS=1500` (1,500 characters per entry).

Two synthetic users stored distinct facts under the same session key and each
retrieved their own fact. Retrying a write produced one result. A long turn
split across two entries, with its last words retrievable. Removing one user
left the other searchable. No answer model or judge ran during this check.
