"""Local, project-only MemOS service for Qwen samples. Run in a fresh directory."""

import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

if __package__:
    from .project_memory import MODEL
else:
    from project_memory import MODEL


SOURCE = Path(__file__).resolve().parents[1] / "clbench/vendor/MemOS/src"
EMBEDDER = "qwen3-embedding:0.6b"
DIM = 1024


class Endpoint:
    """Record the provider's actual model and usage, never the messages or keys."""

    def __init__(self, model, url, key=None):
        parts = urlsplit(url)
        if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Expected an API base URL")
        if parts.scheme != "https" and not (
            parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("Use HTTPS or a local loopback server")
        self.model = model
        self.config = SimpleNamespace(model_name_or_path=model)
        self.client = httpx.Client(
            base_url=url.rstrip("/") + "/", timeout=150, trust_env=False,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    def _request(self, path, **params):
        from memos.llms.usage import CHAT, EMBEDDING, record_usage

        response = self.client.post(path, json={"model": self.model, **params})
        if response.status_code != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status_code}")
        data = response.json()
        usage = data.get("usage") or {}
        audit = dict(time=time.time(), model=data.get("model"), path=path,
                     input_tokens=usage.get("prompt_tokens"),
                     output_tokens=usage.get("completion_tokens", 0))
        with Path("providers.jsonl").open("a") as log:
            print(json.dumps(audit), file=log)
        if data.get("model") != self.model or not usage.get("prompt_tokens"):
            raise ValueError(f"Unexpected model or missing usage for {path}")
        record_usage(EMBEDDING if path == "embeddings" else CHAT, self.model, usage)
        return data

    def generate(self, messages):
        result = self._request(
            "chat/completions", messages=messages, temperature=0, enable_thinking=False,
            max_tokens=4096, stream=False,
        )
        answer = result["choices"][0]["message"]["content"]
        if not answer or not answer.strip():
            raise ValueError("Empty memory model response")
        return answer.strip()

    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            data = self._request("embeddings", input=batch, encoding_format="float")
            rows = sorted(data["data"], key=lambda row: row["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError("Unexpected embedding batch")
            for row in rows:
                v = row["embedding"]
                if len(v) != DIM or not all(map(math.isfinite, v)) or not any(v):
                    raise ValueError("Invalid embedding")
                vectors.append(v)
        return vectors


class UnusedPersonalService:
    """The shared router requires personal services even in a project-only run."""

    def __getattr__(self, key):
        if key in ("stop", "rabbitmq_close"):
            raise AttributeError(key)
        raise RuntimeError(f"Unexpected personal service call: {key}")


def project_components():
    """Use the CL-Bench project-only dependency setup with a local test database."""
    from memos.configs.project_db import PostgresProjectDBConfig
    from memos.plugins.manager import plugin_manager
    from memos.project_dbs.postgres import PostgresProjectDB
    from memos.project_memory.add_store import PostgresAddStore

    plugin_manager.discover()
    config = PostgresProjectDBConfig(
        host="127.0.0.1", port=int(os.environ["PROJECT_DB_PORT"]),
        user="postgres", password=os.environ["PROJECT_DB_PASSWORD"],
        db_name=os.environ["PROJECT_DB_NAME"], schema_name="project_api",
        auto_init=True, embedding_dimension=DIM, text_search_parser="simple", maxconn=32,
    )
    db = PostgresProjectDB(config)
    chat = Endpoint(MODEL, os.environ["OPENAI_API_BASE"], os.environ["OPENAI_API_KEY"])
    vectors = Endpoint(EMBEDDER, os.environ["OLLAMA_API_BASE"])
    components = dict(
        project_db=db, project_llm=chat, project_embedder=vectors,
        project_add_store=PostgresAddStore(config.model_dump(), pool=db.pool),
        llm=chat, embedder=vectors, redis_client=None, graph_db=None,
    )
    plugin_manager.init_components({"shared": components, "configs": {}})
    for name in ("naive_mem_cube", "mem_scheduler", "mem_reader", "feedback_server",
                 "searcher", "deepsearch_agent", "reranker"):
        components[name] = UnusedPersonalService()
    return components


def main():
    os.umask(0o077)
    state = Path.cwd() / "memos-state"
    state.mkdir(exist_ok=True)
    (state / "files").mkdir(exist_ok=True)
    os.environ.update(
        MEMOS_BASE_PATH=str(state), FILE_LOCAL_PATH=str(state / "files"),
        PYTHON_DOTENV_DISABLED="1", HF_HUB_OFFLINE="1", ENABLE_CHAT_API="false",
        MEMOS_ENABLED_PLUGINS="project_memory", PROJECT_MEMORY_POSTGRES_SCHEMA="project_api",
        PROJECT_MEMORY_ENABLE_EVAL_STATUS="true", PROJECT_MEMORY_ENABLE_FLUSH="true",
        PROJECT_MEMORY_EMBEDDER_DIMENSION=str(DIM), PROJECT_MEMORY_ADD_IDLE_MAX_SECONDS="2",
        MEMOS_PROJECT_RETRIEVAL_TIME_SCALE="1200", TOKENIZERS_PARALLELISM="false",
    )
    sys.path.insert(0, str(SOURCE))
    import uvicorn
    from memos.api import handlers

    if not Path(handlers.__file__).resolve().is_relative_to(SOURCE.resolve()):
        raise RuntimeError("Imported the wrong MemOS version")
    # As in clbench/server/start.py, only replace the deployment bootstrap.
    handlers.init_server = project_components
    from memos.api.server_api import app

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["SAMPLE_PORT"]), access_log=False)


if __name__ == "__main__":
    main()
