"""Shared configuration for the reference adapters.

The study runner sends one complete session to ingest(). The original batched
write() interface remains available to external callers.
"""

from __future__ import annotations

import os
import re
import threading
import time

from teamstatebench.config import EMBEDDING, MEMORY, MEMORY_MODEL


def env(name, default=None):
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def base_url():
    return env("TSB_BASE_URL", "http://127.0.0.1:8765/v1").rstrip("/")


def api_key():
    return env("TSB_API_KEY", "local")


def llm_model():
    return env("TSB_LLM", MEMORY_MODEL)


def emb_model():
    return env("TSB_EMB", EMBEDDING)


def topk():
    return int(env("TSB_TOPK", MEMORY["top_k"]))


def namespace():
    return env("TSB_NS", "team_state_bench")


def store_id(timeline_id):
    return namespace() + "-" + timeline_id.replace("/", "--")


def mem_dir():
    return os.path.abspath(env("TSB_MEM_DIR", os.path.join("work", "mem")))


def retry(f, n=3, wait=15):
    """参考结果里的每个系统调用都这样重试：三次，退避 15 秒、30 秒。"""
    for a in range(n):
        try:
            return f()
        except Exception:
            if a == n - 1:
                raise
            time.sleep(wait * (a + 1))


class WholeSession:
    """把同一个会话的几批合回整段，一次交给系统。

    protocol.write_units() 把超过 24000 字符的会话拆成 `<sid>-p0`、`<sid>-p1`……。参考结果
    是整段写入的，所以这里按时间线缓冲：同一条时间线来了新的会话就把上一段交出去；`query()` 之前再
    把还没交的全部交出去。会话在一条时间线里按时间顺序写、检索只发生在写完之后，所以效果和
    “一段会话一次 write”一样。

    子类实现 ingest() 和 retrieve()。
    """

    whole_session = True
    volatile = False            # 记忆是否只在进程内存里（是的话，续跑时运行器会重写已写过的会话）

    def __init__(self):
        self._lock = threading.Lock()
        self._pend = {}             # timeline_id -> (session_id, date, [message, ...])

    # ── 协议入口 ──
    def write(self, timeline_id, session_id, date, messages):
        base = re.sub(r"-p\d+$", "", session_id)
        old = None
        with self._lock:
            cur = self._pend.get(timeline_id)
            if cur is not None and cur[0] != base:
                old = self._pend.pop(timeline_id)
            cur = self._pend.get(timeline_id)
            if cur is None:
                self._pend[timeline_id] = (base, date, [dict(m) for m in messages])
            else:
                cur[2].extend(dict(m) for m in messages)
        if old is not None:
            self.ingest(timeline_id, old[0], old[1], old[2])

    def query(self, timeline_id, text):
        self.flush()
        return self.retrieve(timeline_id, text)

    def flush(self):
        with self._lock:
            items = list(self._pend.items())
            self._pend.clear()
        for timeline_id, (sid, date, msgs) in items:
            self.ingest(timeline_id, sid, date, msgs)

    # ── 子类实现 ──
    def ingest(self, timeline_id, session_id, date, messages):
        raise NotImplementedError

    def retrieve(self, timeline_id, text):
        raise NotImplementedError


def text_of(messages):
    """一段会话的正文：消息之间空一行，顺序不变（角色不写进去，和参考结果一致）。"""
    return "\n\n".join(m["content"] for m in messages)
