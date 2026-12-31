"""EverOS 基线。

    tsb run --memory everos --plan

需要一个已经起好的 EverOS 服务（测试版本为 1.8.0）。

    EVEROS_URL=http://127.0.0.1:8011

没有第三方 Python 依赖，只走它的 HTTP 接口。每条时间线一个 project（`<TSB_NS>-<时间线>`），
一段会话作为一次 add + flush。

EverOS 在后台异步整理，所以 write() 在这里等：直到这段会话的情节能搜到、并且没有未处理的消息才返回。
这样，下一道任务发起检索时，上一段会话已经可见。
"""

import datetime
import json
import os
import sys
import time
import urllib.request

# Resolve shared utilities after installed SDKs.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import WholeSession, env, store_id, retry, topk


def _post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


class EverOS(WholeSession):
    volatile = False

    def __init__(self):
        super().__init__()
        self._url = env("EVEROS_URL", "http://127.0.0.1:8011").rstrip("/")

    def _proj(self, timeline_id):
        return store_id(timeline_id)

    def _search(self, timeline_id, query, k):
        return _post(self._url + "/api/v2/memory/search", {"user_id": "team", "app_id": "default", "project_id": self._proj(timeline_id),
                                                            "query": query, "method": "hybrid", "top_k": k})["data"]

    def ingest(self, timeline_id, session_id, date, messages):
        ts = int(datetime.datetime.fromisoformat(date + "T10:00:00+00:00").timestamp() * 1000)
        proj = self._proj(timeline_id)
        body = {"session_id": session_id, "app_id": "default", "project_id": proj, "messages": [
            {"sender_id": "team" if m["role"] == "user" else "agent", "role": m["role"], "timestamp": ts + i * 60000, "content": m["content"][:20000]}
            for i, m in enumerate(messages)]}
        retry(lambda: _post(self._url + "/api/v2/memory/add", body))
        retry(lambda: _post(self._url + "/api/v2/memory/flush", {"session_id": session_id, "app_id": "default", "project_id": proj}))
        for _w in range(360):       # 最多等一小时
            try:
                d = self._search(timeline_id, messages[0]["content"][:300], 50)
                if any(e.get("session_id") == session_id for e in d.get("episodes") or []) and not d.get("unprocessed_messages"):
                    return
            except Exception:
                pass
            time.sleep(10)
        raise TimeoutError(f"EverOS did not index {proj}/{session_id}")

    def retrieve(self, timeline_id, text):
        d = retry(lambda: self._search(timeline_id, text, topk()))
        out = []
        for e in d.get("episodes") or []:
            facts = [f["content"] for f in e.get("atomic_facts") or []]
            ep = e.get("episode") or e.get("summary") or ""
            out.append("- " + ep + "".join("\n  - " + f for f in facts))
        for x in d.get("profiles") or []:
            out.append("- " + json.dumps(x, ensure_ascii=False)[:600])
        return "\n".join(out)


def create(**kwargs):
    return EverOS()
