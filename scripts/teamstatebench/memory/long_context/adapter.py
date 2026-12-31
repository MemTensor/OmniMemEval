"""Read a trailing token window over complete messages and tool outputs."""
from collections import defaultdict

from teamstatebench.config import MEMORY
from teamstatebench.systems import MemorySystem, sanitize


def _suffix(text, encoder, limit):
    tokens = encoder.encode_ordinary(text)
    if len(tokens) <= limit:
        return text
    start = len(tokens) - limit
    while start < len(tokens):
        try:
            kept = encoder.decode(tokens[start:], errors="strict")
        except UnicodeDecodeError:
            start += 1
            continue
        # Token boundaries at the start of the decoded suffix can shift.
        if len(encoder.encode_ordinary(kept)) <= limit:
            return kept
        start += 1
    return ""


class LongContext(MemorySystem):
    """The newest 120,000 history tokens, including commands and full tool returns."""

    volatile = True
    full_history = True
    limit = MEMORY["history_tokens"]

    def __init__(self):
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("long-context needs tiktoken. Run pip install -e '.[context]'") from exc
        self.encoder = tiktoken.get_encoding("o200k_base")
        self.messages = defaultdict(list)

    def write(self, timeline_id, session_id, date, messages):
        for m in messages:
            text = m["content"].replace("\0", "")
            self.messages[timeline_id].append(sanitize(text))

    def query(self, timeline_id, text):
        return _suffix("\n".join(self.messages[timeline_id]), self.encoder, self.limit)


def create():
    return LongContext()
