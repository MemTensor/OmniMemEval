"""Search functions from GrepMem agents/common.py, MIT. See LICENSE and ../../NOTICE.md."""
import os
import re
import time
from collections import Counter

import regex as _regex

MAX_TOOL_CHARS = int(os.environ.get("BCRL_TOOL_CHARS", 40_000))

GREP_CHARS = int(os.environ.get("BCRL_GREP_CHARS", 6000))

GREP_MAX_MATCHES = int(os.environ.get("BCRL_GREP_MAX_MATCHES", 30))

GREP_LINE_CHARS = int(os.environ.get("BCRL_GREP_LINE_CHARS", 300))

GREP_MAX_CONTEXT = 3

GREP_TIMEOUT = float(os.environ.get("BCRL_GREP_TIMEOUT", 10))

def truncate(s: str, n: int = MAX_TOOL_CHARS) -> str:
    return s if len(s) <= n else s[:n] + f"\n...(truncated {len(s) - n} chars)"

def _as_int(v, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default

def _source_kind(header: str) -> str | None:
    """What produced a history entry ("[turn 3 tool search(...)]" -> tool outputs); None for grep_history output."""
    h = header.lower()
    if "grep_history(" in h:
        return None
    if h.startswith("[step"):
        return "trajectory steps"
    if " tool " in h or h.startswith("[tool"):
        return "tool outputs"
    if "summary" in h:
        return "summaries"
    if "assistant" in h:
        return "your replies"
    return "user messages"

def _clip(line: str, m: re.Match | None) -> str:
    if len(line) <= GREP_LINE_CHARS:
        return line
    start = max(0, min(m.start() - GREP_LINE_CHARS // 3, len(line) - GREP_LINE_CHARS)) if m else 0
    return (
        ("..." if start else "")
        + line[start : start + GREP_LINE_CHARS]
        + ("..." if start + GREP_LINE_CHARS < len(line) else "")
    )

def grep_history(history: list[str], pattern: str, max_matches=10, offset=0, context_lines=1, count=False) -> str:
    """grep over history entries ("[header]\\nbody"). Matches are numbered oldest first and paged with
    max_matches/offset; each group is labeled with its entry header. Earlier grep outputs are skipped (they
    would repeat earlier matches)."""
    try:
        rx = re.compile(pattern, re.I)
    except re.error as e:
        return f"Error: invalid regex: {e}"
    try:
        timed = _regex.compile(pattern, _regex.I) if _regex is not None else None
    except _regex.error:
        timed = None
    deadline = time.monotonic() + GREP_TIMEOUT

    def search(line: str):
        if timed is None:
            return rx.search(line)
        return timed.search(line, timeout=max(0.01, deadline - time.monotonic()))

    try:
        return _grep(history, pattern, search, max_matches, offset, context_lines, count)
    except TimeoutError:
        return (
            f"Error: /{pattern}/ took over {GREP_TIMEOUT:g}s to search (several '.*' on very long lines); "
            "use a simpler, more specific pattern."
        )

def _grep(history, pattern, search, max_matches, offset, context_lines, count) -> str:
    max_matches = max(1, min(_as_int(max_matches, 10), GREP_MAX_MATCHES))
    offset = max(0, _as_int(offset, 0))
    context_lines = max(0, min(_as_int(context_lines, 1), GREP_MAX_CONTEXT))
    if isinstance(count, str):
        count = count.strip().lower() in ("true", "1", "yes")
    entries, hits = [], []
    for ei, entry in enumerate(history):
        header, _, body = entry.partition("\n")
        kind = _source_kind(header)
        lines = body.splitlines() if kind else []
        entries.append((header[:200], lines, kind))
        hits += [(ei, li) for li, line in enumerate(lines) if search(line)]
    if not hits:
        return f"No matches for /{pattern}/."
    by_kind = Counter(entries[ei][2] for ei, _ in hits)
    n_entries = len({ei for ei, _ in hits})
    head = (
        f"{len(hits)} matching line(s) in {n_entries} history entr{'y' if n_entries == 1 else 'ies'} ("
        + ", ".join(f"{c} in {k}" for k, c in by_kind.most_common())
        + ")."
    )
    if count:
        return head
    if offset >= len(hits):
        return f"{head}\nNo matches at offset={offset}."
    out, size, shown, cur, last_end = [], len(head), 0, None, 0
    for ei, li in hits[offset : offset + max_matches]:
        header, lines, _ = entries[ei]
        part = []
        if ei != cur:
            part.append(f"== {header}")
            cur, last_end = ei, 0
        s, e = max(0, li - context_lines, last_end), min(len(lines), li + context_lines + 1)
        if s >= e:  # already shown as context of the previous match
            shown += 1
            continue
        if last_end and s > last_end:
            part.append("  --")
        for j in range(s, e):
            m = search(lines[j])
            part.append(f"  {j + 1}{':' if m else '-'} {_clip(lines[j], m)}")
        text = "\n".join(part)
        if shown and size + len(text) > GREP_CHARS:
            break
        out.append(text)
        size, shown, last_end = size + len(text) + 1, shown + 1, max(last_end, e)
    end = offset + shown
    foot = f"(showing matches {offset + 1}-{end} of {len(hits)}" + (
        f"; call again with offset={end} for more)" if end < len(hits) else ")"
    )
    return truncate("\n".join([head, *out, foot]), GREP_CHARS + 1000)

def grep_call(history: list[str], args: dict) -> str:
    """Run a grep_history tool call with the model's (possibly sloppy) arguments."""
    return grep_history(
        history,
        str(args["pattern"]),
        args.get("max_matches", 10),
        args.get("offset", 0),
        args.get("context_lines", 1),
        args.get("count", False),
    )
