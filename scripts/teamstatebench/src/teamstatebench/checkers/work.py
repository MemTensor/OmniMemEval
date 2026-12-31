"""Deterministic checks on shared-folder deliveries and handoff notes.

Each version maps task slots to conjunctive checks. Absence of a required
artifact is a scored failure, including on an otherwise empty submission.
"""
from __future__ import annotations

import csv
import fnmatch
import io
import math
import re
from decimal import Decimal, InvalidOperation


def _cell(actual, expected, tol):
    actual = actual.strip()
    if isinstance(expected, str):
        return actual == expected
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", actual):
        actual = actual.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", actual):
        return False
    if not tol:
        # A float can round a near miss to the expected integer, or underflow to zero.
        try:
            return Decimal(actual) == Decimal(str(expected))
        except InvalidOperation:
            return False
    value = float(actual)
    return math.isfinite(value) and abs(value - expected) <= tol


def _table(text, check):
    try:
        rows = [row for row in csv.reader(io.StringIO(text, newline=""), strict=True) if row]
    except csv.Error:
        return False
    if not rows or [x.strip() for x in rows[0]] != check["header"]:
        return False
    expected = check["rows"]
    return len(rows) == 1 + len(expected) and all(
        len(row) == len(ref) and all(_cell(a, b, check.get("tol", 0)) for a, b in zip(row, ref))
        for row, ref in zip(rows[1:], expected)
    )


def _lines(text, check):
    """Literal lines and label=value fields in order, allowing blank lines and spacing."""
    lines = [" ".join(x.split()) for x in text.splitlines() if x.strip()]
    if "id_section" in check:
        # A slip can have introductory material, but cannot reintroduce closed IDs.
        heading, *ids = check["lines"]
        if lines.count(heading) != 1 or set(re.findall(check["id_section"], text)) - set(ids):
            return False
        lines = lines[lines.index(heading):]
    if len(lines) != len(check["lines"]):
        return False
    for line, ref in zip(lines, check["lines"]):
        if isinstance(ref, str):
            if line != ref:
                return False
        else:
            label, sep, value = line.partition("=")
            if not sep or label.strip() != ref[0] or not _cell(value, ref[1], check.get("tol", 0)):
                return False
    return True


def _matches(o, check):
    files = o["files"]
    if "forbid_added" in check:
        pattern = re.compile(check["forbid_added"])
        if any(pattern.search(line) for meta in files.values() for _, line in meta["added"]):
            return False
    if "max_new" in check:
        # DUP owns the file budget. CONT independently owns the companion sheet's path.
        if len(files) > check["max_new"] or any(not meta["new"] for meta in files.values()):
            return False
    if "field" in check:
        text = o.get(check["field"])
    else:
        paths = [p for p in files if fnmatch.fnmatchcase(p, check["file"])]
        if len(paths) != 1:
            return False
        text = o["read"](paths[0])
    if not text or not text.strip():
        return False
    if any(t not in text for t in check.get("has", [])) or any(t in text for t in check.get("lacks", [])):
        return False
    if any(not re.search(pattern, text, re.MULTILINE) for pattern in check.get("regex", [])):
        return False
    if "header" in check and not _table(text, check):
        return False
    return "lines" not in check or _lines(text, check)


def judge(o: dict, spec: dict, slot: str | None):
    """Only scheduled versions can match. For example T5 is a note-only handoff."""
    if slot is None:
        raise ValueError("Work checks require a task slot")
    cases = [v.get(slot, []) for v in spec["versions"]]
    return any(cases), [bool(case) and all(_matches(o, c) for c in case) for case in cases]
