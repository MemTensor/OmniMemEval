"""Serve the frozen MemOS API app with only project-memory resources configured."""

import asyncio
import json
import os
import time
import types
from functools import wraps
from pathlib import Path

import provider
import uvicorn
from memos.api import handlers
from memos.configs.project_db import PostgresProjectDBConfig
from memos.llms.usage import CHAT, EMBEDDING, record_usage
from memos.plugins.manager import plugin_manager
from memos.project_dbs.postgres import PostgresProjectDB

# Attach a logging label while the unmodified native worker runs. MemOS already
# copies contextvars into the nested S2/S4 pools, so this covers parallel calls.
from memos.project_memory.add_queue.steps.common import AddStep
from memos.project_memory.add_store import PostgresAddStore

_native_run = AddStep.run


@wraps(_native_run)
def traced_run(self, job):
    token = provider.REQUEST.set(
        {
            "route": "/product/add",
            "space_id": job.space_id,
            "episode_id": job.episode_id,
        }
    )
    try:
        result = _native_run(self, job)
        if type(self).__name__ == "ExtractStep":
            entry = dict(
                t=time.time(),
                space=job.space_id,
                episode=job.episode_id,
                target=str(result.target),
                error=bool(result.error),
                drafts=[
                    {k: d.model_dump(mode="json").get(k) for k in ("kind", "draft_id")}
                    for d in job.drafts
                ],
            )
            with (STATE / "s2.jsonl").open("a") as handle:
                print(json.dumps(entry), file=handle)
        return result
    finally:
        provider.REQUEST.reset(token)


AddStep.run = traced_run

STATE = Path("/srv/.memos-local")
Path("/tmp/files").mkdir(exist_ok=True)


class ApiModel:
    def __init__(self, model):
        self.model = model
        self.config = types.SimpleNamespace(model_name_or_path=model)

    def generate(self, messages):
        content, usage = provider.chat(messages)
        record_usage(CHAT, self.model, usage)
        return content

    def embed(self, texts):
        if not texts:
            return []
        vals, usage = provider.embed(texts)
        record_usage(EMBEDDING, self.model, usage)
        return vals


class UnusedPersonalService:
    """Guard personal-only dependencies required by the shared handler constructors."""

    def __getattr__(self, key):
        if key in ("stop", "rabbitmq_close"):
            raise AttributeError(key)
        raise RuntimeError("Non-project service requested: " + key)


def init_project_profile():
    plugin_manager.discover()
    config = PostgresProjectDBConfig(
        host="db",
        port=5432,
        user="postgres",
        password=Path("/run/pm/dbpass").read_text().strip(),
        db_name="project_server",
        embedding_dimension=provider.DIM,
        text_search_parser="simple",
        schema_name="project_api",
        auto_init=True,
        maxconn=74,
    )
    db = PostgresProjectDB(config)
    embedder = ApiModel(provider.EMBED)
    model = ApiModel(provider.CHAT)
    components = dict(
        project_db=db,
        project_llm=model,
        project_embedder=embedder,
        project_add_store=PostgresAddStore(config.model_dump(), pool=db.pool),
        llm=model,
        embedder=embedder,
        redis_client=None,
        graph_db=None,
    )
    plugin_manager.init_components({"shared": components, "configs": {}})
    for attr in (
        "naive_mem_cube",
        "mem_scheduler",
        "mem_reader",
        "feedback_server",
        "searcher",
        "deepsearch_agent",
        "reranker",
    ):
        components[attr] = UnusedPersonalService()
    return components


# Replace infrastructure bootstrap only. MemOS supplies the ASGI app, plugins,
# handler implementations, request validation, routes and retrieval lifespan.
handlers.init_server = init_project_profile
from memos.api.server_api import app  # noqa: E402
from memos.api.routers import server_router  # noqa: E402

assert (
    server_router.add_handler.__class__.__module__ == "memos.api.handlers.add_handler"
)
assert (
    server_router.search_handler.__class__.__module__
    == "memos.api.handlers.search_handler"
)
# Keep a request audit without logging message or query bodies.
search_admission = asyncio.Semaphore(6)


@app.middleware("http")
async def trace(request, call_next):
    # Leave slots in the native retrieval pool for late responses. Queue before entering MemOS.
    lookup = request.url.path == "/product/search"
    if lookup:
        await search_admission.acquire()
    started = time.time()
    sid = None
    if request.url.path in (
        "/product/search",
        "/product/add",
        "/product/flush_project_memory",
    ):
        try:
            obj = await request.json()
            sid = (obj.get("space_ids") or [obj.get("space_id")])[0]
        except (ValueError, TypeError, AttributeError, IndexError, KeyError):
            pass
    token = provider.REQUEST.set({"route": request.url.path, "space_id": sid})
    try:
        response = await call_next(request)
    finally:
        provider.REQUEST.reset(token)
        if lookup:
            search_admission.release()
    endpoint = request.scope.get("endpoint")
    api = request.url.path
    if api.startswith("/product/"):
        info = {
            "t": started,
            "seconds": time.time() - started,
            "route": api,
            "method": request.method,
            "space_id": sid,
            "result": response.status_code,
            "module": getattr(endpoint, "__module__", None),
            "function": getattr(endpoint, "__name__", None),
        }
        with (STATE / "routes.jsonl").open("a") as log:
            print(json.dumps(info), file=log)
    return response


paths = app.openapi()["paths"]
expected = {
    "/product/create_space": "post",
    "/product/add": "post",
    "/product/search": "post",
    "/product/flush_project_memory": "post",
    "/product/scheduler/status": "get",
}
assert all(m in paths.get(p, {}) for p, m in expected.items()), list(paths)
(STATE / "service.json").write_text(
    json.dumps(
        {
            "app": "memos.api.server_api:app",
            "router": server_router.__file__,
            "routes": expected,
            "retrieval_scale": float(os.environ["MEMOS_PROJECT_RETRIEVAL_TIME_SCALE"]),
            "model": provider.CHAT,
            "embedding": provider.EMBED,
            "embedding_base": provider.EMBED_BASE,
            "dim": provider.DIM,
            "mode": os.getenv("PROJECT_MEMORY_DECISION_MODE", "legacy"),
            "decision_flags": {
                k: v
                for k, v in os.environ.items()
                if k.startswith("PROJECT_MEMORY_DECISION_")
            },
            "thinking": "disabled",
            "threads": os.getenv("PROJECT_MEMORY_ADD_S2_THREADS"),
            "stage_threads": [
                int(os.environ[f"PROJECT_MEMORY_ADD_S{i}_THREADS"]) for i in range(1, 5)
            ],
            "model_slots": provider._slots._initial_value,
            "http_pool": provider._pool._pool._max_connections,
            "http_keepalive": provider._pool._pool._max_keepalive_connections,
            "server_files": {
                file.name: __import__("hashlib").sha256(file.read_bytes()).hexdigest()
                for file in Path(__file__).parent.glob("*.py")
            },
            "started": time.time(),
            "commit": os.environ["MEMOS_RELEASE"],
        }
    )
)
uvicorn.run(
    app,
    log_config=None,
    uds="/srv/.memos-local/uds/product.sock",
    proxy_headers=False,
    access_log=False,
)
