"""mem0 基线。

    tsb run --memory mem0 --plan

需要 `pip install mem0ai`。每条时间线一套本地 qdrant，存在 TSB_MEM_DIR 下（默认 work/mem/mem0/<时间线>），
每条时间线独立存储。LLM 与向量模型走 TSB_BASE_URL 指向的网关。
TSB_EMB_DIMS 配置 Qdrant 的向量维度（默认 1536），须与网关实际返回的维度一致。
"""

import os
import sys

# Resolve shared utilities after installed SDKs.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import WholeSession, api_key, base_url, emb_model, env, llm_model, mem_dir, retry, topk


class Mem0(WholeSession):
    volatile = False

    def __init__(self):
        super().__init__()
        try:
            from mem0 import Memory
        except ImportError as e:  # pragma: no cover - 只在没装依赖时出现
            raise SystemExit("memory/mem0/adapter.py 需要 mem0ai：pip install mem0ai") from e
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        self._Memory = Memory
        self._inst = {}

    def _mem(self, timeline_id):
        with self._lock:
            if timeline_id not in self._inst:
                d = os.path.join(mem_dir(), "mem0", timeline_id)
                os.makedirs(d, exist_ok=True)
                cfg = {"llm": {"provider": "openai", "config": {"model": llm_model(), "openai_base_url": base_url(), "api_key": api_key()}},
                       "embedder": {"provider": "openai", "config": {"model": emb_model(), "openai_base_url": base_url(), "api_key": api_key()}},
                       "vector_store": {"provider": "qdrant", "config": {"path": os.path.join(d, "qdrant"), "collection_name": "team",
                                                              "embedding_model_dims": int(env("TSB_EMB_DIMS", "1536"))}},
                       "history_db_path": os.path.join(d, "history.db")}
                self._inst[timeline_id] = self._Memory.from_config(cfg)
            return self._inst[timeline_id]

    def ingest(self, timeline_id, session_id, date, messages):
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        retry(lambda: self._mem(timeline_id).add(msgs, user_id="team"))

    def retrieve(self, timeline_id, text):
        res = retry(lambda: self._mem(timeline_id).search(text, filters={"user_id": "team"}, top_k=topk()))
        res = res["results"] if isinstance(res, dict) else res
        return "\n".join("- " + (x.get("memory") or "") for x in res)


def create(**kwargs):
    return Mem0()
