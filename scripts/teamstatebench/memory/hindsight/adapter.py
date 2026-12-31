"""Hindsight 基线。

    tsb run --memory hindsight --plan

需要 `pip install hindsight-client`，以及一个已经起好的 hindsight-api 服务：

    HINDSIGHT_URL=http://127.0.0.1:8898

本地服务使用 hindsight-api 和 PostgreSQL，模型指向同一网关，关闭思考。
每条时间线一个 bank（`<TSB_NS>-<时间线>`），一段会话作为一次 retain，检索预算为 4096 token。
"""

import os
import sys
import threading
import time

# Resolve shared utilities after installed SDKs.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import WholeSession, env, store_id, retry, text_of


class Hindsight(WholeSession):
    volatile = False

    def __init__(self):
        super().__init__()
        try:
            from hindsight_client import Hindsight as Client
        except ImportError as e:  # pragma: no cover - 只在没装依赖时出现
            raise SystemExit("memory/hindsight/adapter.py 需要 hindsight-client：pip install hindsight-client") from e
        self._Client = Client
        self._url = env("HINDSIGHT_URL", "http://127.0.0.1:8898").rstrip("/")
        self._local = threading.local()
        self._banks = set()

    def _client(self):
        if not hasattr(self._local, "c"):
            self._local.c = self._Client(base_url=self._url, timeout=1800)
        return self._local.c

    def _bank(self, timeline_id):
        return store_id(timeline_id)

    def ingest(self, timeline_id, session_id, date, messages):
        bank = self._bank(timeline_id)
        if bank not in self._banks:
            try:
                self._client().create_bank(bank_id=bank, name=f"team {timeline_id}")
            except Exception:
                pass        # 已经存在
            self._banks.add(bank)
        response = retry(lambda: self._client().retain(
            bank_id=bank, content=text_of(messages),
            context="sessions of the members of one software team with their coding agents",
            document_id=session_id, timestamp=date + "T10:00:00Z"))
        if not response.success or response.items_count < 1:
            raise RuntimeError(f"Hindsight did not retain {session_id}")

    def retrieve(self, timeline_id, text):
        res = retry(lambda: self._client().recall(bank_id=self._bank(timeline_id), query=text, max_tokens=4096))
        for _e in range(4):     # 并发高时偶发返回空或极少：库里已有内容就等一等再检索（20、40、60、80 秒）
            if len(getattr(res, "results", None) or []) >= 5 or self._bank(timeline_id) not in self._banks:
                break
            time.sleep(20 * (_e + 1))
            res = retry(lambda: self._client().recall(bank_id=self._bank(timeline_id), query=text, max_tokens=4096))
        out = []
        for x in getattr(res, "results", None) or []:
            t = x.get("text") if isinstance(x, dict) else getattr(x, "text", None)
            out.append("- " + (t or str(x)))
        return "\n".join(out)


def create(**kwargs):
    return Hindsight()
