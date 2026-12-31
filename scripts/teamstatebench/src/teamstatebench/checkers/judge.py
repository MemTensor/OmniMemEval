"""Evaluate each entry once and return its trigger and matches in version order."""

from __future__ import annotations

from . import handoff, work

PACKAGE_DIRS = {"click": "src/click", "jinja": "src/jinja2"}


def judge(o: dict, entries: dict | list[str], q: dict | None = None, *, slot: str | None = None) -> dict:
    """Judge a collected workspace or a database answer with its question record.

    Entries with a spec use the handoff or shared-folder rules. Other code entries can also be
    supplied as a list of IDs. Each verdict has the form {"trig": bool, "match": [bool, ...]}.
    """
    from . import entries as rules

    if "repo" in o:
        repo = o["repo"]
        raw = rules.judge_all(repo, o["base_dir"], o["final_dir"], PACKAGE_DIRS[repo], entries)
        return {n: {"trig": v["trig"], "match": [v["old"], v["new"]]} for n, v in raw.items()}

    parsed = None
    out = {}
    for n in entries:
        spec = entries[n].get("spec") if isinstance(entries, dict) else None
        if q is not None:
            spec = dict(spec or {})
            spec.update({k: q[k] for k in ("answer", "answer_type", "tolerance") if k in q})
        if spec and spec["kind"] == "work":
            trig, match = work.judge(o, spec, slot)
        elif spec:
            trig, match = handoff.judge(o, spec)
        else:
            if parsed is None:
                parsed = rules.parse_submission(o)
            old, new = rules.judge_both(n, parsed)
            trig, match = old is not None, [bool(old), bool(new)]
        out[n] = {"trig": trig, "match": match}
    return out
