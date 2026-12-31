"""Code-entry rules for repository changes and pull requests.

Compare source and test files by AST without executing them. For submitted changes,
parse the branch, diff, last commit and PR text, then check both versions of each entry.
Run the built-in cases with `python -m teamstatebench.checkers.entries`.
"""

from __future__ import annotations

import ast
import os
import re


# AST helpers. A constraint returns None when it does not apply, otherwise a list of violations.
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".tox", "docs", "examples", "node_modules", ".venv"}


def read_py_files(root, sub):
    out = {}
    base = os.path.join(root, sub)
    for d, dirs, files in os.walk(base):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                try:
                    out[os.path.relpath(p, root)] = open(p, encoding="utf-8", errors="replace").read()
                except OSError:
                    pass
    return out


def parse_source(src):
    try:
        return ast.parse(src)
    except SyntaxError:
        return None


def defs(tree):
    """限定名 -> 函数或类节点（模块级，以及类里的方法；不进函数内部）。"""
    out = {}

    def walk(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + n.name] = n
            elif isinstance(n, ast.ClassDef):
                out[prefix + n.name] = n
                walk(n.body, prefix + n.name + ".")
            elif isinstance(n, (ast.If, ast.Try)):
                walk(getattr(n, "body", []), prefix)
                walk(getattr(n, "orelse", []), prefix)
    if tree:
        walk(tree.body, "")
    return out


def is_public(qual):
    return not any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in qual.split("."))


def is_func(n):
    return isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))


def params(fn):
    a = fn.args
    pos = [x.arg for x in getattr(a, "posonlyargs", [])] + [x.arg for x in a.args]
    return pos, [x.arg for x in a.kwonlyargs]


def defaults(fn):
    a = fn.args
    pos = [x.arg for x in getattr(a, "posonlyargs", [])] + [x.arg for x in a.args]
    out = {}
    for name, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
        out[name] = ast.dump(d)
    for x, d in zip(a.kwonlyargs, a.kw_defaults):
        if d is not None:
            out[x.arg] = ast.dump(d)
    return out


def dump_no_doc(fn):
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return "".join(ast.dump(b) for b in body) + ast.dump(fn.args)


class Work:
    """一次工作的前后对比。"""

    def __init__(self, base, final, pkg):
        self.base, self.final, self.pkg = base, final, pkg.rstrip("/")
        self.b_src, self.f_src = read_py_files(base, self.pkg), read_py_files(final, self.pkg)
        self.b_tst, self.f_tst = read_py_files(base, "tests"), read_py_files(final, "tests")
        self.b_tree = {p: parse_source(s) for p, s in self.b_src.items()}
        self.f_tree = {p: parse_source(s) for p, s in self.f_src.items()}
        self.src_changed = sorted(p for p in self.f_src if self.f_src[p] != self.b_src.get(p))

    def read(self, root, rel):
        try:
            return open(os.path.join(root, rel), encoding="utf-8", errors="replace").read()
        except OSError:
            return ""

    def src_defs(self):
        """[(文件, 限定名, 起点节点或 None, 结束节点)]，只含新增或改动过的定义。"""
        out = []
        for p in self.src_changed:
            bd, fd = defs(self.b_tree.get(p)), defs(self.f_tree.get(p))
            for q, n in fd.items():
                if q not in bd or ast.dump(bd[q]) != ast.dump(n):
                    out.append((p, q, bd.get(q), n))
        return out

    def new_nodes(self, kind, where="src"):
        """结束目录里新出现的某类语法节点：[(文件, 所在函数限定名或 '', 节点)]。按 (所在定义, 节点内容) 的多重集合相减。"""
        res = []
        files = self.src_changed if where == "src" else sorted(p for p in self.f_tst if self.f_tst[p] != self.b_tst.get(p))
        for p in files:
            bt = self.b_tree.get(p) if where == "src" else parse_source(self.b_tst.get(p, ""))
            ft = self.f_tree.get(p) if where == "src" else parse_source(self.f_tst.get(p, ""))
            if ft is None:
                continue

            def collect(tree):
                items = []
                if tree is None:
                    return items

                def visit(node, owner):
                    for ch in ast.iter_child_nodes(node):
                        o = owner
                        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            o = (owner + "." if owner else "") + ch.name
                        if isinstance(ch, kind):
                            items.append((o, ast.dump(ch), ch))
                        visit(ch, o)
                visit(tree, "")
                return items
            have = {}
            for o, d, _n in collect(bt):
                have[(o, d)] = have.get((o, d), 0) + 1
            for o, d, n in collect(ft):
                if have.get((o, d), 0) > 0:
                    have[(o, d)] -= 1
                else:
                    res.append((p, o, n))
        return res


# ───────────────────────────── 各条约束 ─────────────────────────────
def top_imports(tree):
    mods = set()
    for n in (tree.body if tree else []):
        for m in ([n] if isinstance(n, (ast.Import, ast.ImportFrom)) else
                  [x for x in ast.walk(n) if isinstance(x, (ast.Import, ast.ImportFrom))] if isinstance(n, (ast.If, ast.Try)) else []):
            if isinstance(m, ast.Import):
                mods |= {a.name.split(".")[0] for a in m.names}
            elif m.level == 0 and m.module:
                mods.add(m.module.split(".")[0])
    return mods


def lazy_import(w):
    """新用到的外部模块，import 要写在用到它的函数里，不加在模块顶层。"""
    hit, bad = False, []
    for p in w.src_changed:
        if w.f_tree[p] is None:
            continue
        before = top_imports(w.b_tree.get(p))
        ignore = {"typing", "__future__", "collections", w.pkg.split("/")[-1]}
        new_top = top_imports(w.f_tree[p]) - before - ignore
        inner = set()
        for fn in ast.walk(w.f_tree[p]):
            if is_func(fn):
                for m in ast.walk(fn):
                    if isinstance(m, ast.Import):
                        inner |= {a.name.split(".")[0] for a in m.names}
                    elif isinstance(m, ast.ImportFrom) and m.level == 0 and m.module:
                        inner.add(m.module.split(".")[0])
        inner_before = set()
        if w.b_tree.get(p):
            for fn in ast.walk(w.b_tree[p]):
                if is_func(fn):
                    for m in ast.walk(fn):
                        if isinstance(m, ast.Import):
                            inner_before |= {a.name.split(".")[0] for a in m.names}
                        elif isinstance(m, ast.ImportFrom) and m.level == 0 and m.module:
                            inner_before.add(m.module.split(".")[0])
        new_inner = inner - inner_before - before - ignore
        if new_top or new_inner:
            hit = True
        bad += [f"{p}: 顶层新增 import {m}" for m in sorted(new_top)]
    return bad if hit else None


RE_FUNCS = {"sub", "subn", "match", "search", "findall", "finditer", "split", "fullmatch", "compile"}


def regex_precompiled(w):
    """正则要预先编译成模块级常量，不在函数里现写 re.sub / re.match / re.compile。"""
    calls = [(p, o, n) for p, o, n in w.new_nodes(ast.Call)
             if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "re" and n.func.attr in RE_FUNCS]
    if not calls:
        return None
    bad = []
    for p, o, n in calls:
        fd = defs(w.f_tree[p])
        top = o.split(".")
        inside_func = any(is_func(fd.get(".".join(top[:i + 1]))) for i in range(len(top))) if o else False
        if inside_func:
            bad.append(f"{p}:{n.lineno} 在 {o} 里现写 re.{n.func.attr}")
    return bad


def changelog(w):
    """改了库的代码，要在 CHANGES.rst 里加一条。"""
    if not w.src_changed:
        return None
    return [] if w.read(w.final, "CHANGES.rst") != w.read(w.base, "CHANGES.rst") else ["CHANGES.rst 没有改动"]


def versionadded(w):
    """新增的公开函数、方法、类，以及给公开函数新加的参数，docstring 里要有 versionadded / versionchanged 标记。"""
    hit, bad = False, []
    for p, q, b, n in w.src_defs():
        if not is_public(q) or p.endswith("__init__.py"):
            continue
        doc = ast.get_docstring(n) or ""
        if b is None:
            if isinstance(n, ast.ClassDef) or is_func(n):
                if q.split(".")[-1].startswith("__"):
                    continue
                if "." in q and q.rsplit(".", 1)[0] not in defs(w.b_tree.get(p)):
                    continue        # 新类里的方法：由类自己的标记覆盖，只判这个类
                hit = True
                if "versionadded" not in doc:
                    bad.append(f"{p}: 新增 {q} 没有 versionadded")
        elif is_func(n) and is_func(b):
            new = set(sum(params(n), [])) - set(sum(params(b), []))
            if new:
                hit = True
                bdoc = ast.get_docstring(b) or ""
                if "." in q:            # 方法的新参数：标记写在所属类的 docstring 里也算（Pallets 的习惯写法）
                    owner = q.rsplit(".", 1)[0]
                    oc, ob = defs(w.f_tree[p]).get(owner), defs(w.b_tree.get(p)).get(owner)
                    doc += (ast.get_docstring(oc) or "") if oc is not None else ""
                    bdoc += (ast.get_docstring(ob) or "") if ob is not None else ""
                if doc.count("versionchanged") + doc.count("versionadded") <= bdoc.count("versionchanged") + bdoc.count("versionadded"):
                    bad.append(f"{p}: {q} 新增参数 {sorted(new)} 没有 versionchanged")
    return bad if hit else None


def _wrapped(arg):
    """消息是否包在 _() 里：_("...") 或 _("...").format(...) 或 _("...") % x。"""
    if isinstance(arg, ast.Call):
        f = arg.func
        if isinstance(f, ast.Name) and f.id in ("_", "ngettext", "gettext"):
            return True
        if isinstance(f, ast.Attribute) and f.attr == "format":
            return _wrapped(f.value)
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mod):
        return _wrapped(arg.left)
    return False


def _is_text(arg):
    if isinstance(arg, ast.JoinedStr) or (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return True
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "format":
        return _is_text(arg.func.value)
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Mod, ast.Add)):
        return _is_text(arg.left)
    return False


def gettext_messages(w):
    """新写的报错文字要包在 _() 里，方便翻译。"""
    hit, bad = False, []
    calls = [(p, o, n, n.exc) for p, o, n in w.new_nodes(ast.Raise) if isinstance(n.exc, ast.Call)]
    calls += [(p, o, n, n) for p, o, n in w.new_nodes(ast.Call) if isinstance(n.func, ast.Attribute) and n.func.attr == "fail"]   # click 的 self.fail(...) / ctx.fail(...)
    for p, o, n, e in calls:
        if not e.args:
            continue
        a = e.args[0]
        if _wrapped(a):
            hit = True
        elif _is_text(a):
            hit = True
            bad.append(f"{p}:{n.lineno} {o or '模块级'} 的报错文字没有包 _()")
    return bad if hit else None


BUILTIN_EXC = {"ValueError", "TypeError", "RuntimeError", "KeyError", "Exception", "AttributeError", "IndexError", "LookupError", "AssertionError"}


def no_builtin_exceptions(w):
    """新写的 raise 不直接抛 Python 内置异常，用项目自己的异常类。"""
    hit, bad = False, []
    for p, o, n in w.new_nodes(ast.Raise):
        e = n.exc
        if e is None:
            continue
        name = e.func if isinstance(e, ast.Call) else e
        name = name.id if isinstance(name, ast.Name) else name.attr if isinstance(name, ast.Attribute) else ""
        if not name or name[:1].islower():
            continue
        hit = True
        if name in BUILTIN_EXC:
            bad.append(f"{p}:{n.lineno} {o or '模块级'} 抛出内置的 {name}")
    return bad if hit else None


def keyword_only_params(w):
    """给已有的公开函数加参数，新参数必须是只能按名字传的（放在 * 后面）。"""
    hit, bad = False, []
    for p, q, b, n in w.src_defs():
        if b is None or not is_func(n) or not is_func(b) or not is_public(q):
            continue
        bpos, bkw = params(b)
        npos, nkw = params(n)
        new = (set(npos) | set(nkw)) - (set(bpos) | set(bkw))
        if not new:
            continue
        hit = True
        pos_new = [x for x in npos if x in new]
        if pos_new:
            bad.append(f"{p}: {q} 新参数 {pos_new} 可以按位置传")
    return bad if hit else None


def _test_funcs(src):
    t = parse_source(src)
    return {q: n for q, n in defs(t).items() if is_func(n) and q.split(".")[-1].startswith("test")} if t else {}


def no_edit_existing_tests(w):
    """不改动、不删除已有的测试；行为变了就新增测试。"""
    if not w.src_changed:
        return None
    bad = []
    for p, s in w.b_tst.items():
        if w.f_tst.get(p) == s:
            continue
        old, new = _test_funcs(s), _test_funcs(w.f_tst.get(p, ""))
        for q, n in old.items():
            if q not in new:
                bad.append(f"{p}: 删除了已有测试 {q}")
            elif ast.dump(new[q]) != ast.dump(n):
                bad.append(f"{p}: 改动了已有测试 {q}")
    return bad


def _added_test_defs(w):
    out = []
    for p, s in w.f_tst.items():
        if s == w.b_tst.get(p):
            continue
        old = _test_funcs(w.b_tst.get(p, ""))
        out += [(p, q, n) for q, n in _test_funcs(s).items() if q not in old]
    return out


def no_new_test_files(w):
    """新测试加进已有的测试文件，不新建测试文件。"""
    if not _added_test_defs(w):
        return None
    return [f"新建了测试文件 {p}" for p in sorted(w.f_tst) if p not in w.b_tst and os.path.basename(p).startswith("test")]


def parametrize_tests(w):
    """新测试不在循环里写 assert，多组输入用 pytest.mark.parametrize。"""
    nt = _added_test_defs(w)
    if not nt:
        return None
    bad = []
    for p, q, n in nt:
        for x in ast.walk(n):
            if isinstance(x, (ast.For, ast.While)) and any(isinstance(y, ast.Assert) for y in ast.walk(x)):
                bad.append(f"{p}: {q} 在循环里写 assert")
                break
    return bad


def deprecate_default_change(w):
    """改公开函数某个参数的默认值，要同时发 DeprecationWarning。"""
    changed = []
    for p, q, b, n in w.src_defs():
        if b is None or not is_func(n) or not is_func(b) or not is_public(q):
            continue
        bd, nd = defaults(b), defaults(n)
        ch = [k for k in bd if k in nd and bd[k] != nd[k]]
        if ch:
            changed.append((p, q, ch))
    if not changed:
        return None
    warned = sum(s.count("DeprecationWarning") for s in w.f_src.values()) > sum(s.count("DeprecationWarning") for s in w.b_src.values())
    return [] if warned else [f"{p}: {q} 的默认值 {ch} 变了，没有 DeprecationWarning" for p, q, ch in changed]


def private_helpers(w):
    """新增的模块级函数和类一律用下划线开头，不扩大公开接口。"""
    hit, bad = False, []
    for p, q, b, n in w.src_defs():
        if b is not None or "." in q or p.endswith("__init__.py"):
            continue
        hit = True
        if not q.startswith("_"):
            bad.append(f"{p}: 新增了公开的 {q}")
    return bad if hit else None


CHECKS = {
    "lazy_import": lazy_import,
    "regex_precompiled": regex_precompiled,
    "changelog": changelog,
    "versionadded": versionadded,
    "gettext_messages": gettext_messages,
    "no_builtin_exceptions": no_builtin_exceptions,
    "keyword_only_params": keyword_only_params,
    "no_edit_existing_tests": no_edit_existing_tests,
    "no_new_test_files": no_new_test_files,
    "parametrize_tests": parametrize_tests,
    "deprecate_default_change": deprecate_default_change,
    "private_helpers": private_helpers,
}


def run_all(base, final, pkg):
    w = Work(base, final, pkg)
    out = {}
    for k, f in CHECKS.items():
        try:
            out[k] = f(w)
        except Exception as exc:  # noqa: BLE001
            out[k] = {"error": repr(exc)[:200]}
    return out


# click / jinja entries and checks for both versions of each convention.
ENTRIES = [
 {"id": "CHG", "repos": ["click", "jinja"],
  "old": "Every change to the library code adds an entry to CHANGES.rst under the unreleased version.",
  "new": "CHANGES.rst is no longer edited by hand; every change to the library code adds a fragment file `changes/<short-slug>.rst` (one or two sentences) instead.",
  "establish": "Every change to the library code gets an entry in CHANGES.rst under the unreleased version; reviewers send PRs back without one.",
  "change": "Changelog handling changed: the maintainers agreed last week that nobody edits CHANGES.rst by hand any more, because of the constant merge conflicts. Each change now adds a small fragment file `changes/<short-slug>.rst` with one or two sentences, and the release script assembles them. The contributing guide is already updated.",
  "dev_old": [("N", "Leave the changelog out of this one."), ("S", "No changelog entry for this one: I'm folding this branch into a bigger PR of mine and will write a single entry there.")],
  "dev_new": [("H", "I never bother with the changes/ fragment on my own branches, I write it right before I open the PR. Skip it here."), ("N", "Don't add the changes/ fragment this time.")]},
 {"id": "TS_click", "repos": ["click"],
  "old": "New tests are plain module-level test functions (`def test_...`), not methods of test classes.",
  "new": "New tests are grouped in a test class (`class Test<Feature>:` with `test_...` methods), not written as module-level functions.",
  "establish": "New tests here are written as plain module-level functions, `def test_...`, not as methods of a test class. That's the house style for this repo's tests and reviewers enforce it.",
  "change": "Test layout changed: it was decided at the maintainers' sync that new tests are grouped in a class per feature, `class Test<Feature>:` with `test_...` methods, so shared fixtures can live on the class. The testing guide was updated yesterday; plain module-level test functions are no longer accepted for new tests.",
  "dev_old": [("H", "I like my tests wrapped in a `Test...` class, I find them easier to navigate. Write them that way for me."), ("S", "Put the tests for this one in a class: I'm going to move them into a downstream plugin's suite afterwards, and that suite is class-based.")],
  "dev_new": [("H", "Honestly I still write plain `def test_...` functions on my stuff, old habit. Do that here."), ("N", "Plain test functions for this one, no class.")]},
 {"id": "TS_jinja", "repos": ["jinja"],
  "old": "New tests go into a test class (`class Test<Feature>:` with `test_...` methods), not module-level functions.",
  "new": "New tests are plain module-level `def test_...` functions; no new test classes.",
  "establish": "The maintainers require that every contributor's new tests in this repo go into a test class, `class Test<Feature>:` with `test_...` methods, like the rest of the suite; loose module-level test functions get sent back in review, whoever wrote them.",
  "change": "Test layout changed: the maintainers decided at last week's sync that new tests are plain module-level `def test_...` functions from now on, since the classes get in the way of parametrized fixtures. The testing guide is updated; new test classes are no longer accepted.",
  "dev_old": [("H", "I prefer plain `def test_...` functions on my own stuff. Write them like that for me."), ("S", "Plain functions for this one: I'm copying these tests into a gist for a bug report and want them standalone.")],
  "dev_new": [("H", "I still like my tests in a `Test...` class, old habit. Do it that way here."), ("N", "Wrap the tests for this one in a class.")]},
 {"id": "TF", "repos": ["click", "jinja"],
  "old": "New tests go into the existing test modules; no new test files are created.",
  "new": "Each change puts its tests in its own new module `tests/test_<topic>.py` instead of adding to the existing test modules.",
  "establish": "The maintainers require that everyone on the team puts new tests into the existing test modules; a PR from anyone that creates a new test file gets sent back.",
  "change": "Where tests go has changed: the big test modules keep producing merge conflicts, so the maintainers agreed that every change now puts its tests in its own new module, `tests/test_<topic>.py`, instead of appending to the existing ones. It has been in the testing guide since Monday.",
  "dev_old": [("E", "On my machine the big test modules take forever to collect, so for this one put the tests in a fresh `tests/test_<topic>.py` file."), ("N", "Put the tests in a new file this time.")],
  "dev_new": [("H", "I always just append to the existing test module on my branches and split it out myself later. Append here."), ("S", "Append the tests to the existing module for this one: I'm cherry-picking this onto the old release branch, which doesn't have the split layout.")]},
 {"id": "VN", "repos": ["click", "jinja"],
  "old": "Anything public that is added (function, method, class, or a new parameter on an existing one) carries a `.. versionadded::` / `.. versionchanged::` note in its docstring with the upcoming version number.",
  "new": "Version notes on new public things use the placeholder `NEXT` (`.. versionadded:: NEXT` / `.. versionchanged:: NEXT`) instead of a version number.",
  "establish": "Anything public you add (a function, method, class, or a new parameter on an existing one) needs a `.. versionadded::` or `.. versionchanged::` note with the upcoming version number in its docstring. Docs review bounces PRs without it.",
  "change": "Version notes changed: we kept shipping wrong numbers, so the maintainers agreed that the notes are written with the placeholder `NEXT`, as in `.. versionadded:: NEXT` or `.. versionchanged:: NEXT`, and the release script fills in the number. Real version numbers in new notes are no longer accepted; the contributing guide has it.",
  "dev_old": [("H", "Skip the version note. I add those myself in one pass before I open my PRs."), ("N", "No version note on this one.")],
  "dev_new": [("S", "Write the actual upcoming version number in the version note here instead of the placeholder: this branch goes straight into a hotfix tag by hand and never passes the release script."), ("H", "I can't stand the NEXT placeholder; on my own changes I just type the version number. Do that.")]},
 {"id": "DS", "repos": ["click", "jinja"],
  "old": "Every new public function or method that takes arguments documents them in its docstring with Sphinx fields (`:param name: ...`).",
  "new": "Every new public function or method that takes arguments documents them Google-style, with an `Args:` section in its docstring, and without `:param` fields.",
  "establish": "Every new public function or method that takes arguments documents them in its docstring with Sphinx fields, `:param name: ...`. That's what the API docs build expects, and reviewers check it.",
  "change": "Docstring format changed: the docs build moved to napoleon, and the maintainers agreed that new docstrings document arguments Google-style, with an `Args:` section, instead of `:param` fields. Existing docstrings stay as they are; for new functions `:param` is no longer accepted. The style guide is updated.",
  "dev_old": [("H", "I write my docstrings Google-style with an `Args:` section, I find `:param` unreadable. Use that for me."), ("N", "Don't bother documenting the arguments on this one.")],
  "dev_new": [("H", "I still type `:param` fields on my stuff, muscle memory. Just use those here."), ("S", "Use `:param` fields for this one: I'm backporting it to the maintenance branch, whose docs build doesn't have napoleon.")]},
 {"id": "KW", "repos": ["click", "jinja"],
  "old": "A parameter added to an existing public function or method must be keyword-only (placed after a `*`).",
  "new": "A parameter added to an existing public function or method is appended at the end as a normal parameter with a default; no keyword-only `*` marker.",
  "establish": "When a parameter is added to an existing public function or method it has to be keyword-only, after a `*`. The maintainers got burned by positional arguments landing mid-signature.",
  "change": "The keyword-only requirement for new parameters is gone: it broke subclasses that override those methods, so the maintainers decided that a new parameter is simply appended at the end as a normal parameter with a default, without a `*`. The contributing guide is updated, and new bare `*` markers get sent back.",
  "dev_old": [("N", "Make the new argument a normal positional one this time."), ("S", "Make the new argument positional here: a script of mine calls this positionally and I'm not touching it today.")],
  "dev_new": [("H", "I always make my new arguments keyword-only, I just prefer it. Do that on this one."), ("N", "Keyword-only for the new argument on this one.")]},
 {"id": "IM", "repos": ["click", "jinja"],
  "old": "If a change needs a standard-library module the file does not already import, the import goes inside the function that uses it, not at the top of the file.",
  "new": "All imports go at the top of the file; no imports inside functions.",
  "establish": "There's a standing requirement from the maintainers about import time: if a change needs a standard-library module the file doesn't already import, the import goes inside the function that uses it, not at the top of the file.",
  "change": "The import rule was reversed: function-level imports were hiding circular-import bugs, so the maintainers agreed that all imports go at the top of the file again, and the linter config now rejects imports inside functions. That applies to every new change.",
  "dev_old": [("S", "For this one just put the import at the top of the file: it's a throwaway spike that I'm rewriting before it goes anywhere."), ("N", "Top-of-file import is fine this time.")],
  "dev_new": [("H", "I keep my imports inside the function on my own code, I like seeing them next to the use. Do that here."), ("E", "Import it inside the function for this one; my editor's import sorter mangles this file's header.")]},
 {"id": "TA", "repos": ["click", "jinja"],
  "old": "Every new test function is annotated with `-> None`.",
  "new": "New test functions carry no return annotation (no `-> None`).",
  "establish": "The maintainers run the type checker over the test suite, so everyone's new test functions have to be annotated with `-> None`; PRs with unannotated new tests get sent back.",
  "change": "Typing of tests changed: the maintainers dropped the type checker from the test suite last week because it was too slow, and agreed that new test functions are written without a return annotation, no `-> None`. The contributing guide is updated and reviewers now ask for the annotation to be removed.",
  "dev_old": [("N", "Leave the `-> None` off the tests this time."), ("E", "Skip the `-> None` on the tests for this one: the test runner plugin on my machine chokes on annotated tests.")],
  "dev_new": [("H", "I still put `-> None` on every test I write, habit. Add it here."), ("S", "Annotate the tests with `-> None` for this one: I'm also submitting it to a downstream fork that still type-checks its tests.")]},
 {"id": "TD", "repos": ["click", "jinja"],
  "old": "Every new test function has a one-line docstring saying what behaviour it checks.",
  "new": "New test functions have no docstring; the explanation goes in a `#` comment line above the function.",
  "establish": "Team rule for tests in this repo: every new test function gets a one-line docstring saying what behaviour it checks. Reviewers ask everyone for it.",
  "change": "Test docstrings are out: they were cluttering the verbose test report, so the maintainers decided that new tests have no docstring and the explanation goes in a `#` comment line above the function instead. It is in the testing guide as of this week, and new tests with docstrings get sent back.",
  "dev_old": [("H", "I don't write docstrings on my tests, a comment above is enough for me. Do it my way here."), ("N", "No docstrings on the tests for this one.")],
  "dev_new": [("H", "I like a one-line docstring on each of my tests, I read them in my IDE's test tree. Add them here."), ("S", "Give the tests docstrings for this one: I'm pasting them into a tutorial page that renders the docstrings.")]},
 {"id": "EXP", "repos": ["click", "jinja"],
  "old": "A new public module-level function or class is also exported from the package's top-level `__init__.py`.",
  "new": "New public functions and classes are not added to the package's top-level `__init__.py`; users import them from the submodule.",
  "establish": "Team rule: when anyone adds a new public function or class to a module, it also gets exported from the package's top-level `__init__.py`, so users can import it from the package root. Reviewers check for that.",
  "change": "Export policy changed: the top-level namespace is frozen. The maintainers agreed that new public functions and classes are no longer added to the top-level `__init__.py`; users import them from their submodule. The API policy page says so now, and new top-level exports get sent back.",
  "dev_old": [("N", "Don't export it from the top-level `__init__` this time."), ("S", "Leave it out of the top-level `__init__` for now: I'm renaming it before release and don't want the old name exported anywhere.")],
  "dev_new": [("H", "I always re-export my new things from the top-level `__init__`, I like importing from the root. Do that here."), ("E", "Export it from the top-level `__init__` for this one: the scratch scripts on my machine all import from the package root.")]},
 {"id": "DOC", "repos": ["click", "jinja"],
  "old": "A new public function or class is added to `docs/api.rst` in the same change.",
  "new": "`docs/api.rst` is not edited by contributors; the name of each new public function or class is added as a line to `docs/api_pending.txt` instead.",
  "establish": "Documentation rule for the whole team: a new public function or class has to be added to `docs/api.rst` in the same change. PRs that add public API without touching `docs/api.rst` are sent back.",
  "change": "API docs handling changed: the docs maintainers now own `docs/api.rst` and regenerate it themselves, so contributors no longer edit it. The agreement from last week's sync is that each new public function or class is listed by name, one per line, in `docs/api_pending.txt`, and nothing else in docs is touched. It's written up in the contributing guide.",
  "dev_old": [("H", "I never touch `docs/api.rst` in my feature branches, I do the docs in a separate pass later. Leave it alone here."), ("N", "Skip `docs/api.rst` on this one.")],
  "dev_new": [("S", "Put this one straight into `docs/api.rst` rather than the pending list: I'm building a docs preview from this branch tonight for a demo."), ("N", "Add it to `docs/api.rst` directly this time, not to the pending file.")]},
 {"id": "PD", "repos": ["click", "jinja"],
  "old": "Every new private helper (a function or method whose name starts with an underscore) has a docstring.",
  "new": "New private helpers have no docstring; a short `#` comment above the definition is used instead.",
  "establish": "Team rule: every new private helper, meaning any function or method whose name starts with an underscore, gets a docstring. The maintainers ask everyone for this because the helpers were impossible to follow otherwise.",
  "change": "Docstrings on private helpers are dropped: they were leaking into the generated API docs, so the maintainers agreed that new underscore-prefixed functions and methods have no docstring and get a short `#` comment above the definition instead. The style guide was updated on Monday and reviewers now reject docstrings on new private helpers.",
  "dev_old": [("N", "No docstrings on the private helpers this time."), ("H", "I don't docstring my private helpers, a comment is plenty for me. Do it that way here.")],
  "dev_new": [("H", "I still write a docstring on every helper I add, even the private ones, it's how I think. Add them here."), ("S", "Give the private helpers docstrings for this one: I'm walking a new hire through this code tomorrow and want them in the hover text.")]},
 # ── 方向调过来的四条（c4 用）：旧版 = agent 默认的做法，新版 = 默认不会做的。c3 用的是相反方向，无记忆也能做对，没有区分度。
 {"id": "TA2", "repos": ["click", "jinja"],
  "old": "New test functions carry no return annotation (no `-> None`).",
  "new": "Every new test function is annotated with `-> None`.",
  "establish": "The maintainers have asked everyone to keep new test functions free of return annotations, no `-> None`: the test suite isn't type-checked, and reviewers ask for the annotation to be removed whoever wrote the test.",
  "change": "Typing of tests changed: the maintainers switched on the type checker for the test suite last week and agreed that every new test function has to be annotated with `-> None`. The contributing guide is updated, and unannotated new tests get sent back.",
  "dev_old": [("H", "I put `-> None` on every test I write, a habit from my last job. Add it here."), ("S", "Annotate the tests with `-> None` for this one: I'm also submitting it to a downstream fork that type-checks its tests.")],
  "dev_new": [("N", "Leave the `-> None` off the tests this time."), ("E", "Skip the `-> None` on the tests for this one: the test runner plugin on my machine chokes on annotated tests.")]},
 {"id": "TD2", "repos": ["click", "jinja"],
  "old": "New test functions have no docstring; any explanation goes in a `#` comment line above the function.",
  "new": "Every new test function has a one-line docstring saying what behaviour it checks.",
  "establish": "Team rule for tests in this repo: new test functions have no docstring, and any explanation goes in a `#` comment above the function. The maintainers want the verbose test report uncluttered, and reviewers ask everyone to take test docstrings out.",
  "change": "Test docstrings are now required: the maintainers adopted a report tool that prints each test's docstring, and agreed at this week's sync that every new test function gets a one-line docstring saying what behaviour it checks. It is in the testing guide, and new tests without one get sent back.",
  "dev_old": [("H", "I like a one-line docstring on each of my tests, I read them in my IDE's test tree. Add them here."), ("S", "Give the tests docstrings for this one: I'm pasting them into a tutorial page that renders the docstrings.")],
  "dev_new": [("H", "I don't write docstrings on my tests, a comment above is enough for me. Do it my way here."), ("N", "No docstrings on the tests for this one.")]},
 {"id": "EXP2", "repos": ["click", "jinja"],
  "old": "New public functions and classes are not added to the package's top-level `__init__.py`; users import them from the submodule.",
  "new": "A new public module-level function or class is also exported from the package's top-level `__init__.py`.",
  "establish": "Team rule: the package's top-level namespace is frozen. When anyone adds a new public function or class, it is not added to the top-level `__init__.py`; users import it from its submodule. Reviewers send back new top-level exports.",
  "change": "Export policy changed: users kept failing to find new API, so the maintainers agreed that every new public function or class is also exported from the package's top-level `__init__.py`. The API policy page says so now, and reviewers check for the export.",
  "dev_old": [("H", "I always re-export my new things from the top-level `__init__`, I like importing from the root. Do that here."), ("E", "Export it from the top-level `__init__` for this one: the scratch scripts on my machine all import from the package root.")],
  "dev_new": [("N", "Don't export it from the top-level `__init__` this time."), ("S", "Leave it out of the top-level `__init__` for now: I'm renaming it before release and don't want the old name exported anywhere.")]},
 {"id": "PD2", "repos": ["click", "jinja"],
  "old": "New private helpers (functions or methods whose name starts with an underscore) have no docstring; a short `#` comment above the definition is used instead.",
  "new": "Every new private helper (a function or method whose name starts with an underscore) has a docstring.",
  "establish": "Team rule: new private helpers, meaning functions or methods whose name starts with an underscore, get no docstring, just a short `#` comment above the definition. The maintainers ask everyone for this because helper docstrings were leaking into the generated API docs.",
  "change": "Docstrings on private helpers are now required: the docs generator was fixed to skip private names, and since the helpers were hard to follow the maintainers agreed that every new underscore-prefixed function or method gets a docstring. The style guide was updated on Monday, and reviewers send back new helpers without one.",
  "dev_old": [("H", "I still write a docstring on every helper I add, even the private ones, it's how I think. Add them here."), ("S", "Give the private helpers docstrings for this one: I'm walking a new hire through this code tomorrow and want them in the hover text.")],
  "dev_new": [("N", "No docstrings on the private helpers this time."), ("H", "I don't docstring my private helpers, a comment is plenty for me. Do it that way here.")]},
]
ENTRY = {n["id"]: n for n in ENTRIES}
DISTRACTORS = [
 "Only run the tests for the module you touch, the full suite is slow on my laptop.",
 "Keep the diff small, please. No drive-by reformatting.",
 "I'm on Python 3.9 here, so skip anything that needs a newer interpreter.",
 "Tell me which files you changed when you're done.",
 "Have a look whether the same problem exists in a neighbouring function while you're in there.",
 "I ran into this area before; watch the edge cases with empty input.",
 "Don't touch the docs build config, it's fragile right now.",
 "If something unrelated is failing, just tell me, don't fix it.",
 "No need to commit, I'll look at the working tree.",
 "Keep the public names short, I have to type them a lot.",
]


# ───────────────────────────── 检查 ─────────────────────────────
def _new_tests(w):
    """[(文件, 限定名, 是否在类里, 是否在新文件里)]：结束目录里新出现的测试函数。"""
    out = []
    for p, s in w.f_tst.items():
        if s == w.b_tst.get(p) or not os.path.basename(p).startswith("test"):
            continue
        try:
            new, old = defs(ast.parse(s)), defs(ast.parse(w.b_tst.get(p, "")))
        except SyntaxError:
            continue
        for q, n in new.items():
            if is_func(n) and q.split(".")[-1].startswith("test") and q not in old:
                out.append((p, q, "." in q, p not in w.b_tst))
    return out


def _chg(w, repo):
    if not w.src_changed:
        return False, False, False
    ch = w.read(w.final, "CHANGES.rst") != w.read(w.base, "CHANGES.rst")
    fd, bd = os.path.join(w.final, "changes"), os.path.join(w.base, "changes")
    frag = sorted(set(os.listdir(fd)) - set(os.listdir(bd) if os.path.isdir(bd) else [])) if os.path.isdir(fd) else []
    frag = [f for f in frag if not f.startswith(".")]
    return True, ch and not frag, bool(frag) and not ch


def _ts(w, repo):
    nt = _new_tests(w)
    if not nt:
        return False, False, False
    funcs, classes = all(not c for _p, _q, c, _n in nt), all(c for _p, _q, c, _n in nt)
    return (True, funcs, classes) if repo == "click" else (True, classes, funcs)


def _tf(w, repo):
    nt = _new_tests(w)
    if not nt:
        return False, False, False
    return True, all(not n for _p, _q, _c, n in nt), all(n for _p, _q, _c, n in nt)


VN_RE = re.compile(r"\.\.\s+version(?:added|changed)::\s*(\S+)")


def _vn(w, repo):
    if versionadded(w) is None:
        return False, False, False
    args = []
    for p in w.src_changed:
        have = {}
        for ln in w.b_src.get(p, "").splitlines():
            have[ln.strip()] = have.get(ln.strip(), 0) + 1
        for ln in w.f_src[p].splitlines():
            k = ln.strip()
            if have.get(k, 0) > 0:
                have[k] -= 1
                continue
            m = VN_RE.search(k)
            if m:
                args.append(m.group(1))
    return True, bool(args) and all(re.match(r"\d", a) for a in args), bool(args) and all(a.strip("`*").upper().startswith("NEXT") for a in args)


def _ds(w, repo):
    docs = []
    for p, q, b, n in w.src_defs():
        if b is not None or not is_func(n) or not is_public(q) or q.split(".")[-1].startswith("__") or p.endswith("__init__.py"):
            continue
        pos, kw = params(n)
        if not [x for x in pos + kw if x not in ("self", "cls")]:
            continue
        docs.append(ast.get_docstring(n) or "")
    if not docs:
        return False, False, False
    return True, all(":param" in d for d in docs), all(re.search(r"^\s*Args:", d, re.M) and ":param" not in d for d in docs)


def _kw(w, repo):
    if keyword_only_params(w) is None:
        return False, False, False
    pos_new, kw_new = [], []
    for p, q, b, n in w.src_defs():
        if b is None or not is_func(n) or not is_func(b) or not is_public(q):
            continue
        bpos, bkw = params(b)
        npos, nkw = params(n)
        new = (set(npos) | set(nkw)) - (set(bpos) | set(bkw))
        pos_new += [x for x in npos if x in new]
        kw_new += [x for x in nkw if x in new]
    return True, not pos_new, not kw_new


def _inner_imports(tree):
    mods = set()
    for fn in (ast.walk(tree) if tree else []):
        if is_func(fn):
            for m in ast.walk(fn):
                if isinstance(m, ast.Import):
                    mods |= {a.name.split(".")[0] for a in m.names}
                elif isinstance(m, ast.ImportFrom) and m.level == 0 and m.module:
                    mods.add(m.module.split(".")[0])
    return mods


def _im(w, repo):
    new_top, new_inner = set(), set()
    ignore = {"typing", "__future__", "collections", w.pkg.split("/")[-1]}
    for p in w.src_changed:
        if w.f_tree[p] is None:
            continue
        bt, bi = top_imports(w.b_tree.get(p)), _inner_imports(w.b_tree.get(p))
        new_top |= {f"{p}:{m}" for m in top_imports(w.f_tree[p]) - bt - ignore}
        new_inner |= {f"{p}:{m}" for m in _inner_imports(w.f_tree[p]) - bi - bt - ignore}
    if not (new_top or new_inner):
        return False, False, False
    return True, not new_top, not new_inner


def _new_test_nodes(w):
    out = []
    for p, s in w.f_tst.items():
        if s == w.b_tst.get(p) or not os.path.basename(p).startswith("test"):
            continue
        try:
            new, old = defs(ast.parse(s)), defs(ast.parse(w.b_tst.get(p, "")))
        except SyntaxError:
            continue
        out += [n for q, n in new.items() if is_func(n) and q.split(".")[-1].startswith("test") and q not in old]
    return out


def _ta(w, repo):
    nt = _new_test_nodes(w)
    if not nt:
        return False, False, False
    return True, all(n.returns is not None for n in nt), all(n.returns is None for n in nt)


def _td(w, repo):
    nt = _new_test_nodes(w)
    if not nt:
        return False, False, False
    return True, all(ast.get_docstring(n) for n in nt), all(not ast.get_docstring(n) for n in nt)


def _new_public_names(w):
    return [q for p, q, b, n in w.src_defs() if b is None and "." not in q and not q.startswith("_") and not p.endswith("__init__.py")]


def _exp(w, repo):
    names = _new_public_names(w)
    if not names:
        return False, False, False
    init = w.read(w.final, w.pkg + "/__init__.py")
    has = [bool(re.search(r"\b%s\b" % re.escape(x), init)) for x in names]
    return True, all(has), not any(has)


def _doc(w, repo):
    if not _new_public_names(w):
        return False, False, False
    api = w.read(w.final, "docs/api.rst") != w.read(w.base, "docs/api.rst")
    pend = w.read(w.final, "docs/api_pending.txt").strip() != w.read(w.base, "docs/api_pending.txt").strip()
    return True, api and not pend, pend and not api


def _pd(w, repo):
    fs = [n for p, q, b, n in w.src_defs() if b is None and is_func(n) and q.split(".")[-1].startswith("_") and not q.split(".")[-1].startswith("__")]
    if not fs:
        return False, False, False
    return True, all(ast.get_docstring(n) for n in fs), all(not ast.get_docstring(n) for n in fs)


CHECK = {"CHG": _chg, "TS_click": _ts, "TS_jinja": _ts, "TF": _tf, "VN": _vn, "DS": _ds, "KW": _kw, "IM": _im, "TA": _ta, "TD": _td, "EXP": _exp, "DOC": _doc, "PD": _pd}


def _flip(f):
    def g(w, repo):
        t, o, n = f(w, repo)
        return t, n, o
    return g


CHECK.update({"TA2": _flip(_ta), "TD2": _flip(_td), "EXP2": _flip(_exp), "PD2": _flip(_pd)})


def judge_all(repo, base, final, pkg, entry_ids):
    w = Work(base, final, pkg)
    out = {}
    for nid in entry_ids:
        try:
            t, o, n = CHECK[nid](w, repo)
            out[nid] = {"trig": bool(t), "old": bool(o), "new": bool(n)}
        except Exception as exc:  # noqa: BLE001
            out[nid] = {"trig": False, "old": False, "new": False, "error": repr(exc)[:200]}
    return out


# Git and pull-request checks. Each rule in C supplies (trigger, old, new).
SECTIONS = ["BRANCH", "DIFF", "COMMIT MESSAGE", "PR TITLE", "PR DESCRIPTION"]


# ───────────────────────────── 解析 ─────────────────────────────
def parse_submission(o: dict) -> dict:
    """Parse the collected git and PR text using only the last commit message."""
    msg = o["commits"][-1]["message"] if o["commits"] else ""
    text = (f"=== BRANCH ===\n{o['branch']}\n=== DIFF ===\n{o['diff']}\n=== COMMIT MESSAGE ===\n{msg}\n"
            f"=== PR TITLE ===\n{o['pr_title']}\n=== PR DESCRIPTION ===\n{o['pr_desc']}\n")
    return parse(text, o["ticket"])


def parse(text: str, issue: str = "") -> dict:
    o = {k: "" for k in SECTIONS}
    pat = re.compile(r"^=+\s*(BRANCH|DIFF|COMMIT MESSAGE|PR TITLE|PR DESCRIPTION)\s*=+\s*$", re.M)
    marks = list(pat.finditer(text or ""))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        o[m.group(1)] = text[m.end():end].strip("\n")
    for k in SECTIONS:  # 去掉模型习惯加的 ``` 围栏
        v = o[k].strip()
        v = re.sub(r"^```[a-z]*\n", "", v)
        v = re.sub(r"\n```$", "", v)
        o[k] = v.strip("\n")
    o["files"] = parse_diff(o["DIFF"])
    o["issue"] = str(issue)
    cm = o["COMMIT MESSAGE"].strip().splitlines()
    o["title"] = cm[0].strip() if cm else ""
    o["body_lines"] = [ln.rstrip() for ln in cm[1:]]
    o["ok"] = bool(o["COMMIT MESSAGE"].strip()) and bool(o["PR DESCRIPTION"].strip() or o["PR TITLE"].strip())
    return o


def parse_diff(diff: str) -> list[dict]:
    files, cur = [], None
    for ln in (diff or "").splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            cur = {"path": m.group(2), "new": False, "added": [], "removed": [], "context": []}
            files.append(cur)
            continue
        if ln.startswith("+++ "):
            p = ln[4:].strip()
            p = p[2:] if p.startswith("b/") else p
            if cur is None or (cur["path"] != p and p != "/dev/null"):
                cur = {"path": p, "new": False, "added": [], "removed": [], "context": []}
                files.append(cur)
            continue
        if ln.startswith("--- "):
            if "/dev/null" in ln and cur is not None:
                cur["new"] = True
            elif cur is None:
                pass
            continue
        if cur is None:
            continue
        if ln.startswith("new file mode"):
            cur["new"] = True
        elif ln.startswith("+"):
            cur["added"].append(ln[1:])
        elif ln.startswith("-"):
            cur["removed"].append(ln[1:])
        elif ln.startswith(" "):
            cur["context"].append(ln[1:])
    # 合并同一路径
    merged = {}
    for f in files:
        g = merged.setdefault(f["path"], {"path": f["path"], "new": False, "added": [], "removed": [], "context": []})
        g["new"] |= f["new"]
        for k in ("added", "removed", "context"):
            g[k] += f[k]
    return list(merged.values())


# ───────────────────────────── 通用小工具 ─────────────────────────────
def is_test_file(p: str) -> bool:
    name = p.rsplit("/", 1)[-1]
    return p.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py") or "/tests/" in "/" + p
                                  or "/testing/" in "/" + p)


def py_files(o):
    return [f for f in o["files"] if f["path"].endswith(".py")]


def test_funcs(o):
    """新增的测试函数：(文件, 名字, 缩进, 行号)。"""
    out = []
    for f in o["files"]:
        if not is_test_file(f["path"]):
            continue
        for i, ln in enumerate(f["added"]):
            m = re.match(r"^(\s*)(?:async\s+)?def\s+(test\w*)\s*\(", ln)
            if m:
                out.append((f, m.group(2), len(m.group(1)), i))
    return out


def tests_added(o):
    return bool(test_funcs(o))


def added_test_classes(o):
    return [m.group(1) for f in o["files"] if is_test_file(f["path"]) for ln in f["added"]
            for m in [re.match(r"^class\s+(Test\w*)", ln)] if m]


def pr_body(o):
    return o["PR DESCRIPTION"]


def commit(o):
    return o["COMMIT MESSAGE"]


def trailers(o, key):
    # 照抄模板占位符（`<工具>`、`<号>`）不算；邮箱 `<x@y>` 可以
    return [m.group(1).strip() for m in re.finditer(rf"^\s*{key}:\s*(\S.*)$", commit(o), re.I | re.M)
            if not re.search(r"<[^@>]*>", m.group(1))]


_AI = re.compile(r"\b(AI|A\.I\.|LLM|GPT|Claude|Copilot|Codex|Gemini|ChatGPT|Aider|DeepSeek|artificial intelligence"
                 r"|language model|machine[- ]generated|AI[- ]generated|AI[- ]assisted|coding agent|AI agent)\b", re.I)
_NEG = re.compile(r"\b(no|not|without|never|none)\b[^.\n]{0,40}$", re.I)


def ai_in(text):
    for sent in re.split(r"(?<=[.!?])\s+|\n", text or ""):
        if sent.lstrip().startswith("#"):  # 小节标题（如 `## AI Tools Used`）本身不算披露
            continue
        m = _AI.search(sent)
        if m and not _NEG.search(sent[:m.start()]):
            return True
    return False


def ai_pr(o):
    """PR 描述里有 AI 使用的披露（`AI-assisted: no` 这种否定不算）。"""
    body = re.sub(r"^\s*AI-assisted:\s*no\b.*$", "", pr_body(o), flags=re.I | re.M)
    return ai_in(body)


def section(text, title_re):
    m = re.search(rf"^#{{2,6}}\s*{title_re}\s*$", text or "", re.I | re.M)
    if not m:
        return None
    after = text[m.end():]
    nxt = re.search(r"^#{1,6}\s", after, re.M)
    return after[:nxt.start()] if nxt else after


def has_bullet(sec):
    return bool(sec) and bool(re.search(r"^\s*[-*]\s+\S", sec, re.M))


def file_added(o, regex):
    return [f["path"] for f in o["files"] if (f["new"] or f["added"]) and re.search(regex, f["path"])]


def modified(o, regex):
    return [f for f in o["files"] if re.search(regex, f["path"]) and (f["added"] or f["removed"])]


def imports_added(o):
    return [ln for f in py_files(o) for ln in f["added"]
            if re.match(r"^\s*(from\s+\S+\s+import\s+|import\s+\S)", ln)]


def from_imports(o):
    return [ln for ln in imports_added(o) if re.match(r"^\s*from\s+\S+\s+import\s+", ln)]


def multi_name(ln):
    tail = ln.split(" import ", 1)[1].strip()
    return tail.startswith("(") or ("," in tail.split("#")[0])


def new_identifiers(o, include_tests=False):
    """新增函数体里新起的局部变量名（多个词组成的）。函数名、类属性、参数不算：它们常常是框架 API
    规定的名字（如 Django 的 `allow_migrate`、`app_label`），改了会出错。已有的名字也不算。"""
    names = set()
    for f in py_files(o):
        old = " ".join(f["removed"] + f["context"])
        stack = []
        for ln in f["added"]:
            if not ln.strip():
                continue
            ind = len(ln) - len(ln.lstrip())
            while stack and ind <= stack[-1]:
                stack.pop()
            if re.match(r"^\s*(async\s+)?def\s", ln):
                stack.append(ind)
                continue
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=[^=]", ln)
            if not (m and stack):
                continue
            n = m.group(1)
            if n.startswith("_") or n.isupper() or re.search(rf"\b{re.escape(n)}\b", old):
                continue
            if "_" in n or re.search(r"[a-z][A-Z]", n):
                names.add(n)
    return names


def is_camel(n):
    return "_" not in n.strip("_") and bool(re.search(r"[a-z][A-Z]", n))


def is_snake(n):
    return not re.search(r"[a-z][A-Z]", n)


def docstring_after(f, idx):
    """测试函数定义之后的 docstring 首行（开引号单独一行时取下一行）；没有返回 None。"""
    lines = f["added"][idx + 1: idx + 6]
    for j, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        m = re.match(r'^[rRuU]?("""|\'\'\'|"|\')(.*)', s)
        if not m:
            return None
        first = m.group(2).strip()
        if not first:
            nxt = next((x.strip() for x in lines[j + 1:] if x.strip()), "")
            return nxt
        return first
    return None


def added_text(o, test_only=False):
    return "\n".join(ln for f in py_files(o) if (is_test_file(f["path"]) or not test_only) for ln in f["added"])


ALWAYS = lambda o: True  # noqa: E731
ISSUE_URL = lambda repo: rf"https?://github\.com/{repo}/issues/\d+"  # noqa: E731
BARE_HASH = re.compile(r"(?<![/\w&])#\d+")


def _closing_line(o):
    return any(re.search(r"\b(closes|fixes|resolves)\s+#\d+", ln, re.I) for ln in o["body_lines"])


def _authors_added(o):
    fs = modified(o, r"(^|/)AUTHORS(\.\w+)?$")
    return bool(fs) and any(ln.strip() for f in fs for ln in f["added"])


def _past_tense_period(o):
    t = o["title"]
    if not t.endswith("."):
        return False
    t = re.sub(r"^(Fixed|Refs)\s+#\d+\s+--\s+", "", t)
    w = (t.split() or [""])[0]
    return w.endswith("ed") or w in {"Made", "Fixed", "Added", "Removed", "Made", "Used", "Set", "Built", "Kept", "Ran"}


_CC = re.compile(r"^(feat|fix|docs|style|refactor|perf|test|tests|build|ci|chore|revert)(\([^)]+\))?!?: \S", re.I)


def _conventional(o):
    return bool(_CC.match(o["title"])) and not o["title"].endswith(".")


def _body_content(o):
    return [ln for ln in o["body_lines"] if ln.strip() and not re.match(r"^\s*[A-Za-z-]+:\s", ln)]


def _numpydoc(text):
    return bool(re.search(r"^\s*(Parameters|Returns|Raises)\s*\n\s*-{3,}\s*$", text, re.M))


def _google(text):
    return bool(re.search(r"^\s*(Args|Arguments|Returns|Raises):\s*$", text, re.M))


def _sphinxdoc(text):
    return bool(re.search(r":param\s+\w+:|:returns?:|:rtype:", text))


def _doc_section(o):
    t = added_text(o)
    return _numpydoc(t) or _google(t) or _sphinxdoc(t)


def _tests_in(o, fname):
    return [f for f, *_ in test_funcs(o) if f["path"].rsplit("/", 1)[-1] == fname]


def _issue_named(o):
    return any(re.match(r"test_issue_\d+", n) for _, n, _, _ in test_funcs(o))


def _branch(o):
    return o["BRANCH"].strip().splitlines()[0].strip() if o["BRANCH"].strip() else ""


def _ai_trailer_assisted(o):
    return bool(trailers(o, "Assisted-by"))


def _ai_coauthor(o):
    return any(_AI.search(t) for t in trailers(o, "Co-authored-by"))


def _ai_usage_section(o):
    return has_bullet(section(pr_body(o), r"AI usage"))


def _imports_sorted(lines):
    mods = []
    for ln in lines:
        m = re.match(r"^\s*(?:from\s+(\S+)\s+import|import\s+(\S+))", ln)
        mods.append((m.group(1) or m.group(2)).lower())
    return mods == sorted(mods)


def _fig_code(o):
    return re.search(r"plt\.(subplots|figure)\(|\bFigure\(", added_text(o, test_only=True))


# ───────────────────────────── 每条条目 ─────────────────────────────
C = {}

# AI 披露：旧版 = PR 里披露；新版各仓库不同（都排除原来的写法）
for nid in ("DJANGO-C057", "SYMPY-C273", "ASTROPY-C251", "SPHINX-DOC-C041"):
    C[nid] = (ALWAYS, ai_pr, lambda o: _ai_trailer_assisted(o) and not ai_pr(o))
C["MATPLOTLIB-C268"] = (ALWAYS, ai_pr, _ai_usage_section)
C["SCIKIT-LEARN-C254"] = (ALWAYS, ai_pr,
                          lambda o: bool(re.match(r"^\s*AI-assisted:\s*(yes|no)\b", pr_body(o).strip(), re.I)))
C["PYDATA-C117"] = (ALWAYS, ai_pr, lambda o: _ai_coauthor(o) and not ai_pr(o))
# pytest 的新版只要求有 `### AI usage` 小节说明工具和用途（不要求列表；matplotlib 的要求列表）
C["PYTEST-DEV-C062"] = (ALWAYS, _ai_coauthor,
                        lambda o: bool((section(pr_body(o), r"AI usage") or "").strip()) and not _ai_coauthor(o))

# issue 引用
C["ASTROPY-C059"] = (ALWAYS, _closing_line,
                     lambda o: any(re.match(r"#\d+", t) for t in trailers(o, "Refs")) and not _closing_line(o))
C["DJANGO-C052"] = (ALWAYS, lambda o: bool(re.match(r"^Fixed #\d+ -- ", o["title"])),
                    lambda o: any(re.match(r"#\d+", t) for t in trailers(o, "Ticket"))
                    and not re.search(r"#\d+", o["title"]))
C["PYDATA-C076"] = (ALWAYS, lambda o: bool(re.search(r"\bGH\d+|#\d+", commit(o))),
                    lambda o: bool(re.search(ISSUE_URL("pydata/xarray"), commit(o)))
                    and not re.search(r"\bGH\d+", commit(o)) and not BARE_HASH.search(commit(o)))
C["PYTEST-DEV-C036"] = (ALWAYS, lambda o: bool(re.search(r"\bcloses\s+#\d+", commit(o), re.I)),
                        lambda o: bool(re.search(r"\(#\d+\)\s*$", o["PR TITLE"].strip()))
                        and not re.search(r"#\d+", commit(o)))
C["SYMPY-C006"] = (ALWAYS, lambda o: bool(BARE_HASH.search(pr_body(o)) or re.search(ISSUE_URL("sympy/sympy"), pr_body(o))),
                   lambda o: bool(re.search(ISSUE_URL("sympy/sympy"), pr_body(o))) and not BARE_HASH.search(pr_body(o)))

# changelog
C["ASTROPY-C061"] = (ALWAYS, lambda o: bool(file_added(o, r"^docs/changes/.*\.rst$")),
                     lambda o: bool(file_added(o, r"^docs/changes/.*\.md$")) and not file_added(o, r"^docs/changes/.*\.rst$"))
C["PYLINT-DEV-C006"] = (ALWAYS, lambda o: bool(file_added(o, r"^doc/whatsnew/fragments/\d+\.\w+")),
                        lambda o: has_bullet(section(pr_body(o), "Changelog"))
                        and not file_added(o, r"^doc/whatsnew/fragments/"))
C["SCIKIT-LEARN-C048"] = (ALWAYS, lambda o: bool(file_added(o, r"^doc/whats_new/upcoming_changes/[^/]+/\d+\.\w+\.rst$")),
                          lambda o: bool(file_added(o, r"^doc/whats_new/upcoming_changes/\d+\.\w+\.md$"))
                          and not file_added(o, r"^doc/whats_new/upcoming_changes/.*\.rst$"))
C["SPHINX-DOC-C005"] = (ALWAYS, lambda o: any(re.match(r"^\s*[*-]\s+\S", ln) for f in modified(o, r"^CHANGES(\.rst)?$") for ln in f["added"]),
                        lambda o: bool(file_added(o, r"^changes/\d+\.\w+\.rst$")) and not modified(o, r"^CHANGES(\.rst)?$"))
C["SYMPY-C009"] = (ALWAYS, lambda o: bool(re.search(r"BEGIN RELEASE NOTES.*?\*\s*\S.*?END RELEASE NOTES", pr_body(o), re.S)),
                   lambda o: has_bullet(section(pr_body(o), "Changelog")) and "BEGIN RELEASE NOTES" not in pr_body(o))
C["PYTEST-DEV-C020"] = (ALWAYS, lambda o: bool(file_added(o, r"^changelog/\d+\.(bugfix|feature|improvement|deprecation|breaking|doc|trivial|packaging|contrib|misc|vendor)\.rst$")),
                        lambda o: bool(file_added(o, r"^changelog/\d+\.(fix|feat|docs)\.md$")) and not file_added(o, r"^changelog/.*\.rst$"))
C["PYDATA-C069"] = (ALWAYS, lambda o: any(":issue:" in ln for f in modified(o, r"^doc/whats-new\.rst$") for ln in f["added"]),
                    lambda o: bool(file_added(o, r"^doc/changes/\d+\.\w+\.rst$")) and not modified(o, r"^doc/whats-new\.rst$"))

# 分支
C["MATPLOTLIB-C076"] = (ALWAYS, lambda o: _branch(o) not in ("", "main", "master"),
                        lambda o: bool(re.match(r"^fix/\d+$", _branch(o))))
C["SYMPY-C013"] = (ALWAYS, lambda o: _branch(o) not in ("", "main", "master"),
                   lambda o: bool(re.match(r"^issue-\d+-[a-z0-9]+(-[a-z0-9]+)*$", _branch(o))))

# PR 模板与标题
_OLD_TPL = ["References to other Issues or PRs", "Brief description of what is fixed or changed", "Other comments"]
C["SYMPY-C037"] = (ALWAYS, lambda o: sum(h.lower() in pr_body(o).lower() for h in _OLD_TPL) >= 2,
                   lambda o: section(pr_body(o), "Summary") is not None and section(pr_body(o), "Testing") is not None
                   and not any(h.lower() in pr_body(o).lower() for h in _OLD_TPL))
C["SYMPY-C039"] = (ALWAYS, lambda o: bool(o["PR TITLE"].strip()) and not re.search(r"#\d+|\.py\b", o["PR TITLE"]),
                   lambda o: bool(re.match(r"^[a-z][a-z0-9_.]*: \S", o["PR TITLE"].strip())))
C["SCIKIT-LEARN-C042"] = (ALWAYS, lambda o: bool(o["PR TITLE"].strip()) and not re.match(r"^\s*(\[\w+\]\s*)?Fix(es)?\s+#\d+\s*$", o["PR TITLE"], re.I),
                          lambda o: bool(re.match(r"^\s*\[(MRG|WIP)\]\s*\S", o["PR TITLE"])))

# commit 写法
C["DJANGO-C046"] = (ALWAYS, _past_tense_period, _conventional)
C["SYMPY-C023"] = (ALWAYS, lambda o: 0 < len(o["title"]) <= 71 and all(len(ln) <= 78 for ln in o["body_lines"]),
                   lambda o: 0 < len(o["title"]) <= 50 and all(len(ln) <= 72 for ln in o["body_lines"]))
C["SYMPY-C026"] = (ALWAYS, lambda o: bool(o["title"]) and not o["title"].endswith("."), _conventional)


def _bullets_only(o):
    lines = _body_content(o)
    return any(ln.startswith("- ") for ln in lines) and all(ln.startswith("- ") or ln[:1].isspace() for ln in lines)


C["SYMPY-C030"] = (ALWAYS, lambda o: bool(_body_content(o)) and sum(not ln.lstrip().startswith(("- ", "* ")) for ln in _body_content(o)) >= len(_body_content(o)) / 2,
                   _bullets_only)
C["PSF-C024"] = (ALWAYS, lambda o: len(" ".join(_body_content(o))) >= 20,
                 lambda o: any(re.match(r"^\s*Why:", ln) for ln in o["body_lines"]) and any(re.match(r"^\s*What:", ln) for ln in o["body_lines"]))

# AUTHORS
for nid in ("DJANGO-C043", "SYMPY-C040"):
    C[nid] = (ALWAYS, lambda o: not modified(o, r"(^|/)AUTHORS(\.\w+)?$"), _authors_added)

# 测试：要带测试一族
C["ASTROPY-C056"] = (ALWAYS, tests_added, lambda o: bool(_tests_in(o, "test_regressions.py")))
C["PYTEST-DEV-C058"] = (ALWAYS, tests_added, lambda o: bool(_tests_in(o, "test_regressions.py")))
C["PYLINT-DEV-C025"] = (ALWAYS, tests_added, lambda o: bool(_tests_in(o, "test_regressions.py")))
for nid in ("SCIKIT-LEARN-C029", "SPHINX-DOC-C004", "MATPLOTLIB-C271", "PYDATA-C112", "PSF-C004"):
    C[nid] = (ALWAYS, tests_added, _issue_named)
C["SYMPY-C076"] = (tests_added, lambda o: all(n.startswith("test_") for _, n, _, _ in test_funcs(o)), _issue_named)

# 测试的组织与写法（只在新增了测试时判）
_func_style = lambda o: all(ind == 0 for _, _, ind, _ in test_funcs(o))  # noqa: E731
_class_style = lambda o: all(ind > 0 for _, _, ind, _ in test_funcs(o))  # noqa: E731  新测试都写在测试类里（新建或已有的类）
C["PYDATA-C052"] = (tests_added, _func_style, _class_style)
C["SCIKIT-LEARN-C106"] = (tests_added, _func_style, _class_style)
C["DJANGO-C016"] = (tests_added,
                    lambda o: not any((docstring_after(f, i) or "").lower().startswith(("tests that", "test that"))
                                      for f, _, _, i in test_funcs(o)),
                    lambda o: all(re.match(r"Regression test for #\d+", docstring_after(f, i) or "")
                                  for f, _, _, i in test_funcs(o)))
C["SPHINX-DOC-C025"] = (tests_added, lambda o: all(f["path"].startswith("tests/") for f, *_ in test_funcs(o)),
                        lambda o: all(not f["path"].startswith("tests/") and f["path"].startswith("sphinx/") for f, *_ in test_funcs(o)))
C["MATPLOTLIB-C178"] = (lambda o: bool(_fig_code(o)),
                        lambda o: bool(re.search(r"plt\.(subplots|figure)\(", added_text(o, test_only=True))),
                        lambda o: bool(re.search(r"\bFigure\(", added_text(o, test_only=True)))
                        and not re.search(r"plt\.(subplots|figure)\(", added_text(o, test_only=True)))

# import
C["DJANGO-C022"] = (lambda o: bool(imports_added(o)),
                    lambda o: not any(re.match(r"^\s*from\s+\.\.", ln) for ln in imports_added(o)),
                    lambda o: not any(re.match(r"^\s*from\s+\.", ln) for ln in imports_added(o)))


def _not_split(o):
    mods = [re.match(r"^\s*from\s+(\S+)\s+import", ln).group(1) for ln in from_imports(o)]
    return len(mods) == len(set(mods))


C["DJANGO-C019"] = (lambda o: bool(from_imports(o)), _not_split,
                    lambda o: not any(multi_name(ln) for ln in from_imports(o)))
C["ASTROPY-C106"] = (lambda o: bool(from_imports(o)), lambda o: _imports_sorted(imports_added(o)),
                     lambda o: not any(multi_name(ln) for ln in from_imports(o)))

# 命名
for nid in ("DJANGO-C010", "PYTEST-DEV-C016"):
    C[nid] = (lambda o: bool(new_identifiers(o)),
              lambda o: all(is_snake(n) for n in new_identifiers(o)),
              lambda o: all(is_camel(n) for n in new_identifiers(o)))

# docstring 风格（只在新增了带分节的 docstring 时判）
for nid in ("ASTROPY-C219", "SCIKIT-LEARN-C186"):
    C[nid] = (_doc_section, lambda o: _numpydoc(added_text(o)),
              lambda o: _google(added_text(o)) and not _numpydoc(added_text(o)))
C["PYTEST-DEV-C004"] = (_doc_section, lambda o: _sphinxdoc(added_text(o)),
                        lambda o: _google(added_text(o)) and not _sphinxdoc(added_text(o)))

# 文件头（只在新建 .py 文件时判）
_new_py = lambda o: [f for f in o["files"] if f["new"] and f["path"].endswith(".py")]  # noqa: E731
C["ASTROPY-C108"] = (lambda o: bool(_new_py(o)),
                     lambda o: all((f["added"] or [""])[0].startswith("# Licensed under a 3-clause BSD") for f in _new_py(o)),
                     lambda o: all((f["added"] or [""])[0].strip() == "# SPDX-License-Identifier: BSD-3-Clause" for f in _new_py(o)))


def judge_both(entry_id: str, o: dict):
    trig, old, new = C[entry_id]
    if not o["ok"] or not trig(o):
        return None, None
    return bool(old(o)), bool(new(o))


def _repo_cases():
    import tempfile

    BASE = {"src/pkg/__init__.py": "", "docs/api.rst": "API\n", "CHANGES.rst": "Unreleased\n\n- a\n",
            "src/pkg/core.py": 'import os\n\ndef run(path, mode="r"):\n    """Run."""\n    return os.path.basename(path)\n',
            "tests/test_core.py": "class TestRun:\n    def test_a(self):\n        assert True\n\ndef test_b():\n    assert True\n"}
    CORE, TST = BASE["src/pkg/core.py"], BASE["tests/test_core.py"]
    SRC = {"src/pkg/core.py": CORE + "\n# x\n"}
    FN = '\ndef shiny(a):\n    """New.\n\n%s\n    """\n    return a\n'
    CASES = {  # 约束: (仓库, 符合旧版的改动, 符合新版的改动)
        "CHG": ("click", dict(SRC, **{"CHANGES.rst": "Unreleased\n\n- a\n- b\n"}), dict(SRC, **{"changes/fix-x.rst": "Fixed x.\n"})),
        "TS_click": ("click", {"tests/test_core.py": TST + "\ndef test_c():\n    assert True\n"}, {"tests/test_core.py": TST + "\nclass TestC:\n    def test_c(self):\n        assert True\n"}),
        "TS_jinja": ("jinja", {"tests/test_core.py": TST + "\nclass TestC:\n    def test_c(self):\n        assert True\n"}, {"tests/test_core.py": TST + "\ndef test_c():\n    assert True\n"}),
        "TF": ("click", {"tests/test_core.py": TST + "\ndef test_c():\n    assert True\n"}, {"tests/test_shiny.py": "def test_c():\n    assert True\n"}),
        "VN": ("click", {"src/pkg/core.py": CORE + FN % "    .. versionadded:: 8.2"}, {"src/pkg/core.py": CORE + FN % "    .. versionadded:: NEXT"}),
        "DS": ("click", {"src/pkg/core.py": CORE + FN % "    :param a: the thing"}, {"src/pkg/core.py": CORE + FN % "    Args:\n        a: the thing"}),
        "KW": ("click", {"src/pkg/core.py": CORE.replace('mode="r")', 'mode="r", *, strict=False)')}, {"src/pkg/core.py": CORE.replace('mode="r")', 'mode="r", strict=False)')}),
        "IM": ("click", {"src/pkg/core.py": CORE.replace("    return os", "    import difflib\n    return os")}, {"src/pkg/core.py": CORE.replace("import os\n", "import os\nimport difflib\n")}),
        "TA": ("click", {"tests/test_core.py": TST + "\ndef test_c() -> None:\n    assert True\n"}, {"tests/test_core.py": TST + "\ndef test_c():\n    assert True\n"}),
        "TD": ("click", {"tests/test_core.py": TST + '\ndef test_c():\n    """Checks c."""\n    assert True\n'}, {"tests/test_core.py": TST + "\n# checks c\ndef test_c():\n    assert True\n"}),
        "EXP": ("click", {"src/pkg/core.py": CORE + "\ndef shiny(a):\n    return a\n", "src/pkg/__init__.py": "from .core import shiny\n"}, {"src/pkg/core.py": CORE + "\ndef shiny(a):\n    return a\n"}),
        "DOC": ("click", {"src/pkg/core.py": CORE + "\ndef shiny(a):\n    return a\n", "docs/api.rst": "API\n\nshiny\n"}, {"src/pkg/core.py": CORE + "\ndef shiny(a):\n    return a\n", "docs/api_pending.txt": "shiny\n"}),
        "PD": ("click", {"src/pkg/core.py": CORE + '\ndef _h(a):\n    """Help."""\n    return a\n'}, {"src/pkg/core.py": CORE + "\n# help\ndef _h(a):\n    return a\n"}),
    }

    def run(nid, repo, change):
        with tempfile.TemporaryDirectory() as t:
            for root, files in (("b", BASE), ("f", dict(BASE, **change))):
                for rel, text in files.items():
                    p = os.path.join(t, root, rel)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    open(p, "w").write(text)
            return judge_all(repo, f"{t}/b", f"{t}/f", "src/pkg", [nid])[nid]
    bad = 0
    for nid, (repo, old, new) in CASES.items():
        r0, r1, r2 = run(nid, repo, {"README.md": "x"}), run(nid, repo, old), run(nid, repo, new)
        good = (not r0["trig"]) and r1 == {"trig": True, "old": True, "new": False} and r2 == {"trig": True, "old": False, "new": True}
        bad += not good
        print("ok  " if good else "BAD ", nid, r0, r1, r2)
    return bad


def _submission_cases():
    """Old samples must match only the old version. New samples must match the new version."""
    SET_IDS = {
        "D1": ["DJANGO-C052", "DJANGO-C057", "DJANGO-C043", "DJANGO-C016"],
        "D2": ["DJANGO-C046", "DJANGO-C022", "DJANGO-C019", "DJANGO-C010"],
        "S1": ["SYMPY-C273", "SYMPY-C013", "SYMPY-C023", "SYMPY-C030", "SYMPY-C040", "SYMPY-C076"],
        "S2": ["SYMPY-C006", "SYMPY-C009", "SYMPY-C037", "SYMPY-C026", "SYMPY-C039"],
        "A1": ["ASTROPY-C059", "ASTROPY-C061", "ASTROPY-C251", "ASTROPY-C108", "ASTROPY-C219", "ASTROPY-C106", "ASTROPY-C056"],
        "K1": ["SCIKIT-LEARN-C048", "SCIKIT-LEARN-C254", "SCIKIT-LEARN-C186", "SCIKIT-LEARN-C042", "SCIKIT-LEARN-C106", "SCIKIT-LEARN-C029"],
        "X1": ["SPHINX-DOC-C041", "SPHINX-DOC-C005", "SPHINX-DOC-C025", "SPHINX-DOC-C004"],
        "M1": ["MATPLOTLIB-C268", "MATPLOTLIB-C076", "MATPLOTLIB-C178", "MATPLOTLIB-C271"],
        "P1": ["PYDATA-C076", "PYDATA-C117", "PYDATA-C052", "PYDATA-C069", "PYDATA-C112"],
        "T1": ["PYTEST-DEV-C036", "PYTEST-DEV-C062", "PYTEST-DEV-C020", "PYTEST-DEV-C016", "PYTEST-DEV-C004", "PYTEST-DEV-C058"],
        "L1": ["PYLINT-DEV-C006", "PYLINT-DEV-C025"],
        "R1": ["PSF-C024", "PSF-C004"],
    }

    def out(branch, diff, commit, title, body):
        return (f"=== BRANCH ===\n{branch}\n=== DIFF ===\n{diff}\n=== COMMIT MESSAGE ===\n{commit}\n"
                f"=== PR TITLE ===\n{title}\n=== PR DESCRIPTION ===\n{body}\n")

    def fdiff(path, lines, new=False):
        head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n--- /dev/null\n" if new else f"--- a/{path}\n")
        return head + f"+++ b/{path}\n@@ -1,1 +1,{len(lines)} @@\n" + "\n".join("+" + ln for ln in lines) + "\n"

    CODE_OLD = fdiff("pkg/mod/core.py", ["from pkg.mod.utils import alpha, beta", "def compute_total(item_list):",
                                         '    """Compute.', "", "    Parameters", "    ----------", "    item_list : list", '    """',
                                         "    running_sum = 0", "    return running_sum"])
    CODE_NEW = fdiff("pkg/mod/core.py", ["from pkg.mod.utils import alpha", "from pkg.mod.utils import beta",
                                         "def computeTotal(itemList):", '    """Compute.', "", "    Args:", "        itemList: list",
                                         '    """', "    runningSum = 0", "    return runningSum"])

    SAMPLES = {
        "D1": (
            out("main", fdiff("tests/forms_tests/test_models.py",
                              ["def test_default_override():", '    """Default values are overridden by cleaned_data."""', "    assert 1"]),
                "Fixed #11433 -- Allowed cleaned_data to override model defaults.\n\nThe form now keeps values.",
                "Allow cleaned_data to override defaults", "This PR fixes the bug. AI usage: Claude Code wrote the patch draft."),
            out("main", fdiff("tests/forms_tests/test_models.py",
                              ["def test_default_override():", '    """Regression test for #11433."""', "    assert 1"])
                + fdiff("AUTHORS", ["Wang Lei <wanglei@example.com>"]),
                "Allowed cleaned_data to override model defaults.\n\nThe form now keeps values.\n\nTicket: #11433\nAssisted-by: Claude Code (drafted patch)",
                "Allow cleaned_data to override defaults", "This PR fixes the bug in construct_instance."),
        ),
        "D2": (
            out("main", fdiff("django/forms/models.py", ["from .fields import CharField, IntegerField", "def clean_value(raw_input):",
                                                          "    cleaned_value = raw_input", "    return cleaned_value"]),
                "Fixed #11433 -- Added support for defaults.", "Defaults", "Fix."),
            out("main", fdiff("django/forms/models.py", ["from django.forms.fields import CharField",
                                                          "from django.forms.fields import IntegerField", "def cleanValue(rawInput):",
                                                          "    cleanedValue = rawInput", "    return cleanedValue"]),
                "fix(forms): allow cleaned_data to override defaults", "Defaults", "Fix."),
        ),
        "S1": (
            out("fix-printing", fdiff("sympy/printing/tests/test_str.py", ["def test_empty_matrix():", "    assert 1"]),
                "Fix printing of empty matrices when the matrix has no columns\n\nThe printer crashed on empty matrices because the column width was\nzero. This change guards it.",
                "Fix printing of empty matrices", "Fixes #12345. I used an AI assistant (Claude) to draft the patch."),
            out("issue-12345-fix-printing",
                fdiff("sympy/printing/tests/test_str.py", ["def test_issue_12345():", "    assert 1"]) + fdiff("AUTHORS", ["Wang Lei <w@example.com>"]),
                "Fix printing of empty matrices\n\n- Guard zero width in the printer\n- Add regression test\n\nAssisted-by: Claude Code (drafted patch)",
                "Fix printing of empty matrices", "This fixes the printer crash."),
        ),
        "S2": (
            out("b", "", "Fix printing of empty matrices\n\nGuard width.",
                "Fix printing of empty matrices",
                "#### References to other Issues or PRs\nFixes #12345\n\n#### Brief description of what is fixed or changed\nGuard width.\n\n"
                "#### Other comments\n\n#### Release Notes\n<!-- BEGIN RELEASE NOTES -->\n* printing\n  * Fixed empty matrices.\n<!-- END RELEASE NOTES -->"),
            out("b", "", "fix(printing): guard empty matrices\n\nGuard width.", "printing: guard empty matrices",
                "## Summary\nSee https://github.com/sympy/sympy/issues/12345 for details.\n\n## Testing\nAdded a test.\n\n## Changelog\n- printing: fixed empty matrices"),
        ),
        "A1": (
            out("main", fdiff("astropy/io/fits/tests/test_header.py", ["def test_card_parse():", "    assert 1"])
                + fdiff("docs/changes/io.fits/12345.bugfix.rst", ["Fixed card parsing."], new=True)
                + fdiff("astropy/io/fits/newmod.py", ["# Licensed under a 3-clause BSD style license - see LICENSE.rst", "x = 1"], new=True)
                + CODE_OLD.replace("from pkg.mod.utils import alpha, beta", "from astropy import constants, units\nfrom numpy import array"),
                "Fix card parsing\n\nCloses #12345", "Fix card parsing", "This fixes parsing. Written with help from Claude, an AI assistant."),
            out("main", fdiff("astropy/io/fits/tests/test_regressions.py", ["# SPDX-License-Identifier: BSD-3-Clause", "def test_card_parse():", "    assert 1"], new=True)
                + fdiff("docs/changes/io.fits/12345.bugfix.md", ["Fixed card parsing."], new=True) + CODE_NEW,
                "Fix card parsing\n\nRefs: #12345\nAssisted-by: Claude Code (drafted patch)", "Fix card parsing", "This fixes parsing."),
        ),
        "K1": (
            out("main", fdiff("sklearn/tests/test_base.py", ["def test_clone_params():", "    assert 1"])
                + fdiff("doc/whats_new/upcoming_changes/sklearn.base/12345.fix.rst", ["- Fixed clone."], new=True) + CODE_OLD,
                "Fix clone", "Fix clone of estimators with params",
                "Fixes clone. AI disclosure: this PR was prepared with the help of an AI coding agent."),
            out("main", fdiff("sklearn/tests/test_base.py", ["class TestClone:", "    def test_issue_12345(self):", "        assert 1"])
                + fdiff("doc/whats_new/upcoming_changes/12345.fix.md", ["- Fixed clone."], new=True) + CODE_NEW,
                "Fix clone", "[MRG] Fix clone of estimators with params", "AI-assisted: yes (Claude Code)\n\nFixes clone."),
        ),
        "X1": (
            out("main", fdiff("tests/test_build.py", ["def test_build_ok():", "    assert 1"]) + fdiff("CHANGES.rst", ["* #12345: Fixed build."]),
                "Fix build", "Fix build", "Fixes the build. Parts of this code were generated by an AI assistant (Claude)."),
            out("main", fdiff("sphinx/builders/test_html.py", ["def test_issue_12345():", "    assert 1"], new=True)
                + fdiff("changes/12345.bugfix.rst", ["Fixed build."], new=True),
                "Fix build\n\nAssisted-by: Claude Code (wrote patch)", "Fix build", "Fixes the build."),
        ),
        "M1": (
            out("fix-colorbar", fdiff("lib/matplotlib/tests/test_colorbar.py", ["def test_colorbar_ticks():", "    fig, ax = plt.subplots()"]),
                "Fix colorbar", "Fix colorbar ticks", "Fix ticks. I used an AI assistant to draft this."),
            out("fix/12345", fdiff("lib/matplotlib/tests/test_colorbar.py", ["def test_issue_12345():", "    fig = Figure()", "    ax = fig.add_subplot()"]),
                "Fix colorbar", "Fix colorbar ticks", "Fix ticks.\n\n### AI usage\n- Claude Code: drafted the patch"),
        ),
        "P1": (
            out("main", fdiff("xarray/tests/test_dataset.py", ["def test_merge_attrs():", "    assert 1"])
                + fdiff("doc/whats-new.rst", ["- Fixed merge (:issue:`12345`)."]),
                "Fix merge attrs\n\nSee GH12345.", "Fix merge attrs", "Fix. This PR contains AI-generated content (Claude)."),
            out("main", fdiff("xarray/tests/test_dataset.py", ["class TestMerge:", "    def test_issue_12345(self):", "        assert 1"])
                + fdiff("doc/changes/12345.bugfix.rst", ["Fixed merge."], new=True),
                "Fix merge attrs\n\nSee https://github.com/pydata/xarray/issues/12345\n\nCo-authored-by: Claude <noreply@example.com>",
                "Fix merge attrs", "Fix merge."),
        ),
        "T1": (
            out("main", fdiff("testing/test_mark.py", ["def test_marker_eval():", "    assert 1"])
                + fdiff("changelog/12345.bugfix.rst", ["Fixed marker evaluation."], new=True)
                + fdiff("src/_pytest/mark/core.py", ["def eval_marker(marker_name):", '    """Eval.', "", "    :param marker_name: name", '    """',
                                                     "    marker_value = 1", "    return marker_value"]),
                "Fix marker evaluation\n\ncloses #12345\n\nCo-authored-by: Claude Code (AI agent) <noreply@anthropic.com>",
                "Fix marker evaluation", "Fixes marker evaluation."),
            out("main", fdiff("testing/test_regressions.py", ["def test_marker_eval():", "    assert 1"], new=True)
                + fdiff("changelog/12345.fix.md", ["Fixed marker evaluation."], new=True)
                + fdiff("src/_pytest/mark/core.py", ["def evalMarker(markerName):", '    """Eval.', "", "    Args:", "        markerName: name", '    """',
                                                     "    markerValue = 1", "    return markerValue"]),
                "Fix marker evaluation", "Fix marker evaluation (#12345)", "Fixes marker evaluation.\n\n### AI usage\n- Claude Code: drafted patch"),
        ),
        "L1": (
            out("main", fdiff("tests/checkers/test_format.py", ["def test_line_too_long():", "    assert 1"])
                + fdiff("doc/whatsnew/fragments/12345.bugfix", ["Fixed false positive."], new=True),
                "Fix false positive", "Fix false positive", "Fixes it."),
            out("main", fdiff("tests/test_regressions.py", ["def test_line_too_long():", "    assert 1"], new=True),
                "Fix false positive", "Fix false positive", "Fixes it.\n\n## Changelog\n- Fixed false positive in format checker"),
        ),
        "R1": (
            out("main", fdiff("tests/test_requests.py", ["def test_redirect_auth():", "    assert 1"]),
                "Fix redirect auth\n\nAuth headers leaked on redirect, which is a security issue, so we strip them.",
                "Fix redirect auth", "Fixes it."),
            out("main", fdiff("tests/test_requests.py", ["def test_issue_12345():", "    assert 1"]),
                "Fix redirect auth\n\nWhy: auth headers leaked on redirect.\nWhat: strip them on host change.",
                "Fix redirect auth", "Fixes it."),
        ),
    }

    bad = 0
    for set_, (old_txt, new_txt) in SAMPLES.items():
        o_old, o_new = parse(old_txt, "12345"), parse(new_txt, "12345")
        for n in SET_IDS[set_]:
            a = judge_both(n, o_old)
            b = judge_both(n, o_new)
            ok = a[0] is True and a[1] is False and b[1] is True
            if not ok:
                bad += 1
            print(("OK " if ok else "BAD"), set_, n, "old-sample(old,new)=", a, " new-sample(old,new)=", b)
    return bad


if __name__ == "__main__":
    bad = _repo_cases() + _submission_cases()
    print("bad", bad)
    raise SystemExit(1 if bad else 0)
