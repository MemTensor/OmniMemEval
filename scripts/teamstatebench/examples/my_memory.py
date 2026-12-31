"""Minimal in-memory adapter for TeamStateBench.

    tsb run --memory examples/my_memory.py --plan

The example ranks stored messages by word overlap, then returns up to 12
in chronological order. Replace write() and query() with your own logic.
"""
import re
import threading


class MyMemory:
    def __init__(self):
        self.store = {}  # One list of messages per timeline.
        self.lock = threading.Lock()  # Different timelines can run in parallel.
        # Optional for model-backed adapters in live runs:
        # from teamstatebench import MemoryClient
        # self.client = MemoryClient()  # .chat(messages) and .embed(texts)

    def write(self, timeline_id, session_id, date, messages):
        """Store one batch and make it searchable before returning.

        Use the full timeline_id (e.g. team_handoff/WH-02) as the memory
        namespace. Long sessions arrive in 24,000-character batches with
        session IDs ending in -p0, -p1, etc. The date is in YYYY-MM-DD form.
        Messages have role and content fields and include tool calls and
        outputs in chronological order. Wait for any indexing to finish here.
        """
        with self.lock:
            self.store.setdefault(timeline_id, []).extend(m["content"] for m in messages)

    def query(self, timeline_id, text):
        """Retrieve context for the first 1,500 characters of a task request.

        The runner wraps nonempty text in <team_memory>. Return an empty
        string to omit the memory block.
        """
        words = set(re.findall(r"[a-z0-9_]+", text.lower()))
        with self.lock:
            items = list(self.store.get(timeline_id, []))
        scored = sorted(range(len(items)), key=lambda i: -len(words & set(re.findall(r"[a-z0-9_]+", items[i].lower()))))[:12]
        return "\n".join(items[i] for i in sorted(scored))
