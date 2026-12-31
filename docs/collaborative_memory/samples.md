# MemOS single-task checks

[中文版](./samples_zh.md)

These **paid** checks exercise one task per benchmark. One task can make many
model requests. Both task execution and memory extraction use `qwen3.8-flash`.
Ollama supplies local 1,024-dimensional `qwen3-embedding:0.6b` vectors. Keep
these checks separate from the [historical results](./results.md).

## Local service

Start in the repository root on a Linux x86-64 host with Docker, Python 3.12
and 3.13, and a running Ollama server. Set `OPENAI_API_BASE` to an HTTPS
endpoint ending in `/v1` and export `OPENAI_API_KEY` through your secret
manager. The provider must support Chat Completions and streaming Responses
and return the actual model ID and token usage. Use a fresh database and
unused ports. Keep the output private as it includes agent traces and answers.

```bash
umask 077
root="$PWD"
out="$(mktemp -d)"
export PROJECT_DB_PORT=25930 PROJECT_DB_NAME=sample SAMPLE_PORT=25931
export PROJECT_DB_PASSWORD="$(python3.12 -c 'import secrets; print(secrets.token_hex(24))')"
export OLLAMA_API_BASE=http://127.0.0.1:11434/v1
export MEMOS_PRODUCT_URL="http://127.0.0.1:$SAMPLE_PORT/product"
ollama pull qwen3-embedding:0.6b
python3.12 -m venv "$out/service"
"$out/service/bin/pip" install --no-deps -r scripts/clbench/server/requirements.txt
pg="$(docker run -d -p "127.0.0.1:$PROJECT_DB_PORT:5432" \
  -e POSTGRES_DB="$PROJECT_DB_NAME" -e POSTGRES_PASSWORD="$PROJECT_DB_PASSWORD" \
  -v "$root/scripts/clbench/server/init.sql:/docker-entrypoint-initdb.d/init.sql:ro" \
  pgvector/pgvector:pg17)"
until docker exec "$pg" pg_isready -h 127.0.0.1 -U postgres -d sample; do sleep 1; done
(cd "$out" && exec service/bin/python "$root/scripts/collaborative_memory/sample_server.py") \
  >"$out/server.log" 2>&1 &
server=$!
echo "$out"
curl -fsS --retry 30 --retry-connrefused --retry-delay 2 "http://127.0.0.1:$SAMPLE_PORT/health"
```

The service uses [MemOS](../../scripts/clbench/vendor/MemOS/) `66f2fb78`
with the project-memory plugin and enables evaluation-only status and flush
routes on loopback. Check `server.log` if startup fails. Run the next commands
in the same shell after the health check succeeds.

## TeamStateBench

Use the six work sessions M1–M6 before WR-09/T1 and omit the intervening
X sessions. The original runner retrieves context, launches Codex, scores
the delivery against three checks and writes the task back. On Linux set
the temporary gateway to the private Docker bridge IP accessible from the
container. Restrict access to this bridge. On a VM use a reachable host
address and a corresponding local bind address instead.

```bash
docker build -t "${TSB_IMAGE:-teamstatebench:1}" scripts/teamstatebench/environments/image
export TSB_GATEWAY_BIND="$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')"
export TSB_GATEWAY_HOST="$TSB_GATEWAY_BIND" TSB_DISABLE_THINKING=1
"$out/service/bin/python" scripts/collaborative_memory/team_sample.py --output "$out/team"
```

Inspect `team/summary.json` for the memory observed in the task input,
token counts, SR, PS and write-back. Use `team/checks.json` for the individual
verdicts and `team/responses.json` for provider receipts.

## CL-Bench

Use the first question in the default run (seed 42, run index 0). The
[ICLSystem](../../scripts/clbench/vendor/benchmark/src/systems/icl/system.py)
starts with an empty space and queries a temporary copy of `products.db`.
After scoring, write the interaction and feedback, then search the same
question again. This checks retrieval without making a second attempt or
measuring transfer to the next question.

```bash
python3.13 -m venv "$out/clenv"
"$out/clenv/bin/pip" install -r scripts/clbench/requirements.txt requests
(cd scripts/clbench && "$out/clenv/bin/python" bench.py data)
"$out/clenv/bin/python" scripts/collaborative_memory/cl_sample.py --output "$out/cl"
```

If you already have the original database, skip the data command and pass
`--db /path/to/products.db` to the sample. Its SHA-256 must match. Inspect
`cl/cl_result.json` for SQL query count, correctness, points and recall length.
`cl/cl_requests.jsonl` records model usage and `cl/cl_verdict.json` saves
the scored interaction before write-back.

## Verification and shutdown

Check each sample's `project.jsonl` for space and task IDs, Episode stage
5 (`DONE`), completed write receipts and recall counts. Before searching
written data the client also checks that no Episodes or staged items remain
pending after topic formation. `providers.jsonl` records model and token
usage for the memory service. A completed task can score zero. If a write
is interrupted, inspect its task ID before starting another run.

Stop the sample services, retaining the output directory and database.

```bash
kill "$server"
docker stop "$pg"
```
