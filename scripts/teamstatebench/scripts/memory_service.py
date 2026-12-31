"""Start the Hindsight or EverOS service with the paper's model and indexing settings."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from teamstatebench.config import MEMORY_MODEL, EMBEDDING, MEMORY
from teamstatebench.paper import configure

ROOT = Path(__file__).resolve().parents[1]


def initialize_everos(work):
    """Create missing starter files with the pinned CLI, preserving existing settings."""
    root = work / "everos"
    if not all((root / name).is_file() for name in ("everos.toml", "ome.toml")):
        subprocess.run([str(Path(sys.executable).with_name("everos")), "init", "--root", str(root)],
                       check=True)


def service_command(name, work, port, memory_model=MEMORY_MODEL, embedding_model=EMBEDDING):
    proxy = os.environ["TSB_BASE_URL"].rstrip("/")
    token = os.environ["TSB_API_KEY"]
    os.environ.update(UV_THREADPOOL_SIZE="2", HF_HUB_DISABLE_TELEMETRY="1",
                      ANONYMIZED_TELEMETRY="false", PYTHONDONTWRITEBYTECODE="1")
    if name == "hindsight":
        if not os.environ.get("HINDSIGHT_API_DATABASE_URL"):
            raise SystemExit("Set HINDSIGHT_API_DATABASE_URL to a dedicated pgvector database.")
        settings = dict(LLM_PROVIDER="openai", LLM_MODEL=memory_model, LLM_BASE_URL=proxy, LLM_API_KEY=token,
                        EMBEDDINGS_PROVIDER="openai", EMBEDDINGS_OPENAI_MODEL=embedding_model,
                        EMBEDDINGS_OPENAI_BASE_URL=proxy, EMBEDDINGS_OPENAI_API_KEY=token,
                        RERANKER_PROVIDER="rrf", OTEL_TRACES_ENABLED="false", HOST="127.0.0.1",
                        PORT=str(port), WORKER_HTTP_PORT=str(port + 1), LLM_MAX_CONCURRENT="24",
                        LLM_TIMEOUT="300")
        os.environ.update({"HINDSIGHT_API_" + k: v for k, v in settings.items()})
        return [str(Path(sys.executable).with_name("hindsight-api")), "--port", str(port),
                "--host", "127.0.0.1", "--log-level", "warning"]
    settings = dict(LLM__MODEL=memory_model, LLM__API_KEY=token, LLM__BASE_URL=proxy,
                    EMBEDDING__MODEL=embedding_model, EMBEDDING__API_KEY=token, EMBEDDING__BASE_URL=proxy,
                    EMBEDDING__DIM=str(MEMORY["embedding_dimensions"]), EMBEDDING__TIMEOUT_SECONDS="150",
                    MEMORIZE__ASYNC_QUEUE__MAX_CONCURRENCY="12", EMBEDDING__MAX_CONCURRENT="12",
                    OME__MAX_CONCURRENT_RUNS="24", API__HOST="127.0.0.1", OBSERVABILITY__ENABLED="false")
    os.environ.update({"EVEROS_" + k: v for k, v in settings.items()})
    os.environ["MALLOC_ARENA_MAX"] = "2"
    return [sys.executable, "-uB", str(ROOT / "memory/_study/everos_chunks.py"), "server", "start",
            "--root", str(work / "everos"), "--port", str(port), "--log-level", "WARNING"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("hindsight", "everos"))
    parser.add_argument("--work", type=Path, default=Path("work/services"))
    parser.add_argument("--port", type=int, help="default 8898 (Hindsight) or 8011 (EverOS)")
    parser.add_argument("--memory-model", default=MEMORY_MODEL)
    parser.add_argument("--embedding-model", default=EMBEDDING)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Disable PYTHONOPTIMIZE to keep study assertions enabled.")
    work = args.work.resolve()
    os.umask(0o077)
    work.mkdir(parents=True, exist_ok=True)
    configure(work, "services", args.memory_model, args.embedding_model)
    if args.name == "everos":
        initialize_everos(work)
    cmd = service_command(args.name, work, args.port or (8898 if args.name == "hindsight" else 8011),
                          args.memory_model, args.embedding_model)
    os.chdir(work)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
