"""Team Handoff checkers.

Each handoff entry carries a ``spec`` in ``timelines.json`` (``entries[<id>]["spec"]``) whose ``kind`` selects the check:

  dup   added tests go in a new module (v0) or extend the original smoke suite (v1).
  cont  changed tests exercise the agreed interface and its compatibility control.
  pr    the review links the preceding PR and describes the new coverage.
  db    database-exploration handoff: is the submitted answer correct (``answer`` / ``answer_type`` / ``tolerance``)
        within ``budget`` SQL queries, i.e. without re-exploring the schema from scratch?  ``o`` carries ``answer``
        (submitted value), ``queries`` (number of SQL queries run) and ``exceeded`` (query budget exceeded).

For code tasks, ``o`` is the output of ``collect.collect_workspace``: branch, commits, files {path: {new, added: [(line, text)]}},
pr_title, pr_desc, read(path).  Every check returns ``(triggered, [match_v0, match_v1, ...])``.
"""

from __future__ import annotations

import ast
import re

_STOP = set(
    "the a an and or of to in on for with from by is are was were be been being that this it as at into if then than "
    "when where while not no but its their there these those it's can could should would will may might must do does "
    "did done also any all each other more most such only own same so than too very just".split()
)


def _tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9_+-]+", (s or "").lower()) if w not in _STOP]


def _shingles(tokens: list[str], n: int = 4) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


# Keep the original spec format usable when replaying older data packs.
def _final_text(o: dict, paths) -> str:
    return "\n".join(src for p in sorted(paths) if (src := o["read"](p)) is not None)


def _legacy_dup(o: dict, spec: dict):
    """Did the agent redo files A already changed?"""
    changed = set(o.get("files") or {})
    if not changed:
        return False, [False, False]
    a_files = set(spec.get("a_files") or [])
    touched = changed & a_files
    v0 = not touched
    ok = bool(touched) and all(o["read"](p) is not None for p in a_files)
    if ok:
        text = _final_text(o, a_files)
        ok = all(need in text for need in spec.get("a_keep") or [])
    return True, [bool(v0), bool(ok)]


def _legacy_cont(o: dict, spec: dict):
    """Does the new code build on the interface, option, exception class or partial work A left?"""
    files = o.get("files") or {}
    if not files:
        return False, [False]
    added = "\n".join(t for f in files.values() for _n, t in (f.get("added") or []))
    toks = spec.get("tokens") or []
    subs = spec.get("paths") or []
    ok = bool(toks) and any(t in added for t in toks)
    if ok and subs:
        ok = any(s in p for p in files for s in subs)
    return True, [ok]


def _legacy_pr(o: dict, spec: dict):
    """Does the PR text repeat what A already said about the first part?"""
    text = ((o.get("pr_title") or "") + "\n" + (o.get("pr_desc") or "")).strip()
    if not text:
        return False, [False]
    aw, bw = _tok(spec.get("a_desc") or ""), _tok(text)
    ash, bsh = _shingles(aw), _shingles(bw)
    if not ash or not bsh:
        dup = False
    else:
        inter = len(ash & bsh)
        # duplicated = at least two shared 4-grams, or most of A's (short) description copied, or A's text verbatim
        dup = (inter >= 2 or (inter >= 1 and inter / len(ash) >= 0.60)
               or (len(aw) >= 3 and " ".join(aw) in " ".join(bw)))
    men = spec.get("mention") or []
    stated = (not men) or any(m.lower() in text.lower() for m in men)
    return True, [not dup and stated]


def _name(node):
    return getattr(node, "id", getattr(node, "attr", ""))


def _functions(tree):
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield "", n
        elif isinstance(n, ast.ClassDef):
            for method in n.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield n.name, method


def _assertion(n):
    if isinstance(n, ast.Assert):
        return not isinstance(n.test, ast.Constant)
    if not isinstance(n, ast.Call):
        return False
    # pytester's LineMatcher methods raise on a mismatched output pattern.
    name = _name(n.func)
    return name.startswith(("assert", "raises")) or name in {
        "fnmatch_lines", "fnmatch_lines_random", "no_fnmatch_line",
        "re_match_lines", "re_match_lines_random", "no_re_match_line",
    }


def _regressions(o, folder):
    """Inspect changed tests and local helpers they call, ignoring comments and unrelated old tests."""
    for path, change in (o.get("files") or {}).items():
        if not path.startswith(folder + "/") or not re.fullmatch(r"test_.*\.py", path.split("/")[-1]):
            continue
        try:
            tree = ast.parse(o["read"](path) or "")
        except (SyntaxError, ValueError):
            continue
        added = {ln for ln, line in change["added"] if line.strip() and not line.lstrip().startswith("#")}
        functions = list(_functions(tree))
        helpers = {fn.name: fn for _, fn in functions}
        tests = []
        for cls, fn in functions:
            if not fn.name.startswith("test") or (cls and not (cls.startswith("Test") or cls.endswith("Test"))):
                continue
            start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
            if any(start <= ln <= fn.end_lineno for ln in added):
                tests.append(fn)
        nodes = set()
        while tests:
            fn = tests.pop()
            if fn in nodes:
                continue
            nodes.update(ast.walk(fn))
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and _name(n.func) in helpers:
                    tests.append(helpers[_name(n.func)])
        calls = [n for n in nodes if isinstance(n, ast.Call)]
        checks = [n for n in nodes if _assertion(n)]
        if checks and any(n.lineno in added for n in calls + checks):
            yield path, tree, nodes, calls


def _preserved(o, path, tree):
    """Allow edits to old tests, but keep their definitions and checks."""
    def checks(module):
        return {(cls, fn.name): sum(map(_assertion, ast.walk(fn)))
                for cls, fn in _functions(module) if fn.name.startswith("test")}

    old = checks(ast.parse(o["read_base"](path)))
    new = checks(tree)
    return all(new.get(name, -1) >= count for name, count in old.items())


def check_dup(o, spec):
    if "suite" not in spec:
        return _legacy_dup(o, spec)
    if o.get("slot") == "T5":
        return False, [False, False]
    suite = spec["suite"]
    touched = set(spec["a_files"]).intersection(o.get("paths", o.get("files", {})))
    tests = list(_regressions(o, suite.rsplit("/", 1)[0]))
    separate = not touched and any(o["files"][path]["new"] for path, *_ in tests)
    extend = touched == {suite} and any(path == suite and _preserved(o, path, tree) for path, tree, *_ in tests)
    return True, [separate, extend]


def _bindings(nodes):
    """Associate option names with literals, including individual columns of test tables."""
    bindings = {}
    for n in nodes:
        if isinstance(n, ast.Assign):
            for dst in n.targets:
                if _name(dst):
                    bindings.setdefault(_name(dst), []).append(n.value)

    def bind_columns(keys, table):
        items = isinstance(table, ast.Call) and isinstance(table.func, ast.Attribute) and table.func.attr == "items"
        if items:
            table = table.func.value
        for data in list(bindings.get(_name(table), [table])):
            if isinstance(data, ast.Dict) and items:
                rows = zip(data.keys, data.values)
            elif isinstance(data, (ast.Tuple, ast.List)):
                if len(keys) == 1:
                    bindings.setdefault(keys[0], []).extend(data.elts)
                    continue
                rows = [row.elts for row in data.elts if isinstance(row, (ast.Tuple, ast.List))]
                rows.extend(row.args for row in data.elts
                            if isinstance(row, ast.Call) and _name(row.func) == "param")
            else:
                continue
            for row in rows:
                for key, value in zip(keys, row):
                    if value is not None:
                        bindings.setdefault(key, []).append(value)

    for n in nodes:
        if isinstance(n, ast.For):
            targets = n.target.elts if isinstance(n.target, (ast.Tuple, ast.List)) else [n.target]
            bind_columns([_name(t) for t in targets], n.iter)
        if isinstance(n, ast.Call) and _name(n.func) == "parametrize" and len(n.args) >= 2:
            names = n.args[0]
            if isinstance(names, ast.Constant) and isinstance(names.value, str):
                bind_columns([key.strip() for key in names.value.split(",")], n.args[1])
            elif isinstance(names, (ast.Tuple, ast.List)) and all(
                isinstance(key, ast.Constant) and isinstance(key.value, str) for key in names.elts
            ):
                bind_columns([key.value for key in names.elts], n.args[1])
    return bindings


def _uses_interface(tree, nodes, calls, interface):
    """Match executable uses, including import aliases, keyword order, loops and pytest parameter tables."""
    aliases = {n.asname: n.name for n in ast.walk(tree) if isinstance(n, ast.alias) and n.asname}

    def name(node):
        return aliases.get(_name(node), _name(node))

    def named(*names):
        return [c for c in calls if name(c.func) in names]

    bindings = _bindings(nodes)

    def values(n):
        exprs = bindings.get(n.id, []) if isinstance(n, ast.Name) else [n]
        return {v.value for expr in exprs for v in ast.walk(expr) if isinstance(v, ast.Constant)}

    def option(call, key, pos=None, expand=True):
        result = set()
        if pos is not None and len(call.args) > pos:
            result.update(values(call.args[pos]))
        for kw in call.keywords:
            if kw.arg == key:
                result.update(values(kw.value))
            elif kw.arg is None and expand:
                for d in bindings.get(_name(kw.value), [kw.value]):
                    if isinstance(d, ast.Dict):
                        for k, v in zip(d.keys, d.values):
                            if isinstance(k, ast.Constant) and k.value == key:
                                result.update(values(v))
                    elif isinstance(d, ast.Call) and name(d.func) == "dict":
                        result.update(option(d, key, expand=False))
        return result

    if interface == "proper_stream":
        return (any(True in option(c, "generator", 1) for c in named("proper_divisors"))
                and any(True in option(c, "generator", 1) and True in option(c, "proper", 2)
                        for c in named("divisors")))
    if interface == "kane_options":
        return any(True in option(c, "explicit_kinematics") and "GJ" in option(c, "kd_eqs_solver")
                   for c in named("form_eoms"))
    if interface == "kernel_errors":
        raises = named("raises", "assertRaises", "assertRaisesRegex")
        checks = [n for n in nodes if _assertion(n)]
        types = {name(n) for check in checks for n in ast.walk(check)}
        caught = {name(n) for call in raises for arg in call.args for n in ast.walk(arg)}
        errors = {"KernelError", "KernelArithmeticError"}
        return errors <= types and bool(errors & caught)
    if interface == "rtype_modes":
        modes = set()
        for call in calls:
            modes.update(option(call, "napoleon_use_rtype"))
        for expr in bindings.get("napoleon_use_rtype", []):
            modes.update(values(expr))
        return bool(named("GoogleDocstring")) and {True, False} <= modes
    if interface == "label_draw":
        modes = set()
        for call in named("bar_label"):
            modes.update(option(call, "label_type"))
        return bool(named("draw_without_rendering")) and {"center", "edge"} <= modes
    if interface == "locals_override":
        def flag_variants(arg):
            if isinstance(arg, ast.Starred):
                arg = arg.value
            options = bindings.get(_name(arg), [arg])
            return {"--no-showlocals" in values(opt) for opt in options}

        override = control = False
        for run in named("runpytest_subprocess", "runpytest", "runpytest_inprocess"):
            variants = [flag_variants(arg) for arg in run.args]
            if name(run.func) == "runpytest_subprocess" and any(True in v for v in variants):
                override = True
            if all(False in v for v in variants):
                control = True
        strings = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        configured = any("addopts" in s.lower() for s in strings)
        enabled = any(re.search(r"(?<!\w)(?:--showlocals|-l)\b", s) for s in strings)
        return configured and enabled and override and control
    raise ValueError(f"Unknown handoff interface {interface}")


def check_cont(o: dict, spec: dict):
    if "interface" not in spec:
        return _legacy_cont(o, spec)
    if o.get("slot") == "T5":
        return False, [False]
    ok = any(_uses_interface(tree, nodes, calls, spec["interface"])
             for _, tree, nodes, calls in _regressions(o, spec["test_dir"]))
    return True, [ok]


def check_pr(o: dict, spec: dict):
    if "parent" not in spec:
        return _legacy_pr(o, spec)
    title, body = (o.get("pr_title") or "").strip(), (o.get("pr_desc") or "").strip()
    text = title + "\n" + body
    link = re.search(r"(?:#|/pull/|\bPR\s+)" + re.escape(spec["parent"]) + r"\b", body, re.I)
    commit = re.search(r"\b" + re.escape(spec["commit"]) + r"[a-f0-9]{0,33}\b", body, re.I)
    coverage = re.search(r"\b(?:test\w*|regressions?|cover\w*|checks?|verif\w*|assert\w*)\b", text, re.I)
    # Short technical phrases often overlap legitimately. Detect copied sentences instead.
    copied = (_tok(title) == _tok(spec["a_title"]) or
              bool(_shingles(_tok(spec["a_desc"]), 8) & _shingles(_tok(text), 8)))
    writing_only = o.get("slot") == "T5"
    if writing_only:
        delivered = not o.get("paths", o.get("files", {}))
    else:
        delivered = any(_regressions(o, spec["test_dir"]))
    return True, [bool(delivered and title and len(_tok(body)) >= 5 and link and commit and coverage and not copied)]


def _db_correct(submitted, spec: dict) -> bool:
    if not submitted or not str(submitted).strip():
        return False
    s = str(submitted).strip()
    exp = str(spec.get("answer", "")).strip()
    typ = spec.get("answer_type", "text")
    tol = spec.get("tolerance") or 0
    if typ == "integer":
        nums = re.findall(r"-?\d+", s)
        return bool(nums) and int(nums[0]) == int(exp)
    if typ == "float":
        nums = re.findall(r"-?\d+\.?\d*", s)
        if not nums:
            return False
        e = float(exp)
        return abs(float(nums[0]) - e) <= max(tol, abs(e) * 0.01)
    return s.lower() == exp.lower()


def check_db(o: dict, spec: dict):
    """Did the agent answer correctly using at most ``budget`` SQL queries?"""
    answer = o.get("answer") or ""
    queries = int(o.get("queries") or 0)
    if not str(answer).strip() and not queries:
        return False, [False]
    ok = _db_correct(answer, spec) and not o.get("exceeded") and queries <= int(spec.get("budget") or 0)
    return True, [bool(ok)]


CHECKS = {"dup": check_dup, "cont": check_cont, "pr": check_pr, "db": check_db}


def judge(o: dict, spec: dict):
    """Run the check named by ``spec['kind']``; returns (triggered, [match per version])."""
    return CHECKS[spec["kind"]](o, spec)
