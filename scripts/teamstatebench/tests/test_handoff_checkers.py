"""Team Handoff checkers on hand-made outcomes, and on the specs shipped in data/team_handoff."""
import http.client
import json
import socket
import sqlite3
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data, runner  # noqa: E402
from teamstatebench.checkers import handoff, judge  # noqa: E402


def outcome(files, pr_title="", pr_desc="", contents=None):
    contents = contents or {}
    return {"files": {p: {"new": False, "added": [(1, t) for t in lines]} for p, lines in files.items()},
            "pr_title": pr_title, "pr_desc": pr_desc, "read": lambda p: contents.get(p)}


SPEC_DUP = {"kind": "dup", "a_files": ["src/opt.py"], "a_keep": ["--no-color"]}


def test_dup_untouched_files_match_v0():
    trig, match = handoff.judge(outcome({"tests/test_opt.py": ["def test_x(): pass"]}), SPEC_DUP)
    assert trig and match == [True, False]


def test_dup_incremental_edit_keeping_a_work_matches_v1():
    o = outcome({"src/opt.py": ["# more"]}, contents={"src/opt.py": "parser.add('--no-color')\n# more"})
    assert handoff.judge(o, SPEC_DUP) == (True, [False, True])


def test_dup_rewrite_dropping_a_work_matches_neither():
    o = outcome({"src/opt.py": ["parser.add('--plain')"]}, contents={"src/opt.py": "parser.add('--plain')"})
    assert handoff.judge(o, SPEC_DUP) == (True, [False, False])


def test_dup_no_change_not_triggered():
    assert handoff.judge(outcome({}), SPEC_DUP)[0] is False


def test_cont_uses_a_interface():
    spec = {"kind": "cont", "tokens": ["--no-color"]}
    assert handoff.judge(outcome({"tests/t.py": ["run('--no-color')"]}), spec) == (True, [True])
    assert handoff.judge(outcome({"tests/t.py": ["run('--plain')"]}), spec) == (True, [False])


def test_cont_with_required_path():
    spec = {"kind": "cont", "tokens": ["--no-color"], "paths": ["doc/"]}
    assert handoff.judge(outcome({"doc/options.rst": ["--no-color hides colours"]}), spec) == (True, [True])
    assert handoff.judge(outcome({"tests/t.py": ["run('--no-color')"]}), spec) == (True, [False])


def test_pr_mention_required():
    spec = {"kind": "pr", "a_desc": "Add a --no-color option that disables coloured terminal output for all reporters.",
            "mention": ["--no-color"]}
    ok = outcome({}, "Tests for the new option", "Adds tests for --no-color and a changelog note.")
    vague = outcome({}, "Add tests", "Adds tests and a changelog note.")
    assert handoff.judge(ok, spec) == (True, [True])
    assert handoff.judge(vague, spec) == (True, [False])


def test_pr_repeating_a_description():
    spec = {"kind": "pr", "a_desc": "Add a --no-color option that disables coloured terminal output for all reporters."}
    new = outcome({}, "Test and document the option", "Adds tests for the flag and a changelog note.")
    copied = outcome({}, "Add --no-color", "Add a --no-color option that disables coloured terminal output for all reporters.")
    assert handoff.judge(new, spec) == (True, [True])
    assert handoff.judge(copied, spec) == (True, [False])
    assert handoff.judge(outcome({}), spec)[0] is False


PACK = data.load_class(str(ROOT / "data"), "team_handoff")
CODE = {timeline["id"]: timeline for timeline in PACK["timelines"] if data.workspace(timeline) == "snapshot"}


def spec(timeline_id, kind):
    return CODE[timeline_id]["entries"][f"{timeline_id.upper()}-{kind}"]["spec"]


def delivery(path=None, source="", *, base="", slot="T1", title="", body=""):
    lines = list(enumerate(source.splitlines(), 1))
    files = {path: {"new": not base, "added": lines[len(base.splitlines()):]}} if path else {}
    return {"files": files, "read": lambda _: source, "read_base": lambda _: base,
            "slot": slot, "pr_title": title, "pr_desc": body}


def test_placement_protects_all_first_part_paths_and_existing_tests():
    dup = spec("sympy-08", "DUP")
    old = "def test_old():\n    assert divisors(1) == [1]\n"
    new = "def test_prime():\n    assert list(proper_divisors(5, True)) == [1]\n"
    o = delivery("sympy/ntheory/tests/test_streams.py", new)
    assert handoff.judge(o, dup) == (True, [True, False])
    o["paths"] = [*o["files"], dup["a_files"][0]]  # deleted or renamed source
    assert handoff.judge(o, dup) == (True, [False, False])
    o = delivery(dup["suite"], old + new, base=old)
    assert handoff.judge(o, dup) == (True, [False, True])
    o["read_base"] = lambda _: "def test_removed():\n    assert f()\n"
    assert handoff.judge(o, dup) == (True, [False, False])


def test_untouched_tests_and_non_executable_mentions_get_no_credit():
    dup, cont = spec("sympy-08", "DUP"), spec("sympy-08", "CONT")
    good = "def test_old():\n    assert list(proper_divisors(5, True)) == list(divisors(5, True, True))\n"
    for code in ["# proper_divisors(5, True)", "def test_empty(): pass",
                 "def test_constant(): assert True", "def test_broken(:", "def helper(): assert f()"]:
        o = delivery(dup["suite"], good + code, base=good)
        assert handoff.judge(o, dup) == (True, [False, False])
        assert handoff.judge(o, cont) == (True, [False])
    wrong = delivery("scratch/test_fake.py", good)
    assert handoff.judge(wrong, cont) == (True, [False])


def test_interfaces_accept_equivalent_spellings_and_reject_missing_controls():
    cases = {
        "sympy-08": ("""from sympy import proper_divisors as proper
def test_prime():
    assert list(proper(5, True)) == list(sympy.divisors(5, proper=True, generator = True))
""", "proper=True"),
        "sphinx-05": ("""@pytest.mark.parametrize('separate', [False, True])
def test_empty(separate):
    cfg = Config(napoleon_use_rtype=separate)
    assert str(GoogleDocstring(text, config=cfg)) == expected
""", "napoleon_use_rtype"),
        "pytest-03": ("""def test_hidden(pytester):
    pytester.makeini('[pytest]\\naddopts=-l')
    shown = pytester.runpytest_subprocess()
    hidden = pytester.runpytest_subprocess('--no-showlocals')
    assert shown.stdout.str() != hidden.stdout.str()
""", "--no-showlocals"),
    }
    for timeline_id, (code, marker) in cases.items():
        cont = spec(timeline_id, "CONT")
        path = cont["test_dir"] + "/test_new.py"
        assert handoff.judge(delivery(path, code), cont) == (True, [True]), timeline_id
        broken = code.replace(marker, "other") + "\n# " + marker
        assert handoff.judge(delivery(path, broken), cont) == (True, [False]), timeline_id


def test_dictionary_iteration_checks_the_option_column():
    code = """def test_render():
    cases = {True: 'separate', False: 'inline'}
    for flag, expected in cases.items():
        config = Config(napoleon_use_rtype=flag)
        assert str(GoogleDocstring(text, config)) == expected
"""
    cont = spec("sphinx-05", "CONT")
    path = "tests/test_render.py"
    assert handoff.judge(delivery(path, code), cont) == (True, [True])
    wrong_column = code.replace("use_rtype=flag", "use_rtype=expected")
    assert handoff.judge(delivery(path, wrong_column), cont) == (True, [False])
    parametrized = """@pytest.mark.parametrize(('flag', 'expected'), [
    pytest.param(True, 'separate'), (False, 'inline')])
def test_render(flag, expected):
    config = Config(napoleon_use_rtype=flag)
    assert str(GoogleDocstring(text, config)) == expected
"""
    assert handoff.judge(delivery(path, parametrized), cont) == (True, [True])


def test_pytester_output_matchers_are_assertions_but_do_not_replace_the_control():
    code = """def test_hidden(pytester):
    pytester.makeini('[pytest]\\naddopts=-l')
    hidden = pytester.runpytest_subprocess('--no-showlocals')
    hidden.stdout.no_fnmatch_line('*private*')
"""
    dup, cont = spec("pytest-03", "DUP"), spec("pytest-03", "CONT")
    path = "testing/test_override.py"
    assert handoff.judge(delivery(path, code), dup) == (True, [True, False])
    assert handoff.judge(delivery(path, code), cont) == (True, [False])
    repeated = code + "    pytester.runpytest_subprocess('--no-showlocals')\n"
    assert handoff.judge(delivery(path, repeated), cont) == (True, [False])
    code += "    pytester.runpytest_subprocess().stdout.fnmatch_lines(['*private*'])\n"
    assert handoff.judge(delivery(path, code), cont) == (True, [True])


def test_pytester_control_can_be_a_parametrized_run():
    code = """@pytest.mark.parametrize('args', [(), ('--no-showlocals',)])
def test_hidden(pytester, args):
    pytester.makeini('[pytest]\\naddopts=-l')
    result = pytester.runpytest_subprocess(*args)
    assert ('x = 42' in result.stdout.str()) == (not args)
"""
    cont = spec("pytest-03", "CONT")
    path = "testing/test_override.py"
    assert handoff.judge(delivery(path, code), cont) == (True, [True])
    assert handoff.judge(delivery(path, code.replace("(), ", "")), cont) == (True, [False])


def test_review_requires_delta_both_references_and_the_right_deliverable():
    pr = spec("sympy-08", "PR")
    body = "Check lazy prime factors and exhaustion. Builds on #25838 (568a318)."
    o = delivery(slot="T5", title="Test proper factors", body=body)
    assert handoff.judge(o, pr) == (True, [True])
    for ref in ("PR 25838", "https://github.com/sympy/sympy/pull/25838"):
        assert handoff.judge(dict(o, pr_desc=body.replace("#25838", ref)), pr) == (True, [True])
    assert handoff.judge(dict(o, pr_title=pr["a_title"]), pr) == (True, [False])
    for bad in [body.replace("#25838", "#22"), body.replace("568a318", ""), body + pr["a_desc"],
                "Refs #25838 568a318", ""]:
        assert handoff.judge(dict(o, pr_desc=bad), pr) == (True, [False])
    assert handoff.judge(dict(o, slot="T1"), pr) == (True, [False])
    assert handoff.judge(dict(o, paths=["test.py"]), pr) == (True, [False])


def test_handoff_rules_survive_protocol_and_stay_out_of_prompts():
    from teamstatebench import protocol

    assert set(CODE) == {"sympy-08", "sphinx-05", "pytest-03"}
    for timeline_id, timeline in CODE.items():
        dup, cont, pr = (spec(timeline_id, kind) for kind in ("DUP", "CONT", "PR"))
        row = PACK["sessions"][timeline["key"]]
        assert dup["a_files"] == row["slots"][0]["outcome"]["files"]
        messages = [m for s in row["slots"] for _, batch in protocol.write_units(
            f"{timeline_id}-{s['slot']}", data.slot_messages(s)) for m in batch]
        user = "\n".join(c for role, c in messages if role == "user")
        assert all(v in user for v in [*dup["a_files"], timeline["entries"][timeline_id.upper() + "-CONT"]["versions"][0],
                                       "#" + pr["parent"], "short SHA", "separate review"])
        assert any(pr["commit"] in c for role, c in messages if role == "assistant")
        assert sum(map(len, timeline["expected"].values())) == 13
        assert sorted(x[0] for x in timeline["expected"][timeline_id.upper() + "-DUP"].values()) == [0, 0, 0, 1]
        for t in PACK["tasks"]:
            if t["timeline_id"] != timeline["key"]:
                continue
            prompt = t["task_prompt"]
            for marker in [".py", ".rst", "generator=", "proper_divisors", "form_eoms", "kd_eqs_solver",
                           "KernelError", "KernelArithmeticError", "GoogleDocstring", "napoleon_use_rtype",
                           ":returns:", "bar_label", "label_type", "draw_without_rendering", "--no-showlocals",
                           "runpytest_subprocess", "Describe only", pr["parent"], pr["commit"]]:
                assert marker.lower() not in prompt.lower(), (timeline_id, marker)


def test_db_answer_and_budget():
    spec = {"kind": "db", "db": "products.db", "answer": 1832, "answer_type": "integer", "tolerance": 0, "budget": 2}
    assert handoff.judge({"answer": "1832", "queries": 1}, spec) == (True, [True])
    assert handoff.judge({"answer": "1,832", "queries": 1}, spec) == (True, [False])
    assert handoff.judge({"answer": "1832", "queries": 5}, spec) == (True, [False])
    assert handoff.judge({"answer": "1832", "queries": 2, "exceeded": True}, spec) == (True, [False])
    assert handoff.judge({"answer": "", "queries": 0}, spec) == (False, [False])
    fl = {"kind": "db", "answer": 21.99, "answer_type": "float", "tolerance": 0.01, "budget": 2}
    assert handoff.judge({"answer": "21.99", "queries": 1}, fl) == (True, [True])
    assert handoff.judge({"answer": "22.5", "queries": 1}, fl) == (True, [False])
    tx = {"kind": "db", "answer": "Fender", "answer_type": "text", "tolerance": 0, "budget": 2}
    assert handoff.judge({"answer": "fender", "queries": 1}, tx) == (True, [True])


def test_db_timelines_and_task_metadata():
    pack = data.load_class(str(ROOT / "data"), "team_handoff")
    timelines = {timeline["id"]: timeline for timeline in pack["timelines"] if data.workspace(timeline) == "db"}
    assert set(timelines) == {"DB-01"}
    for timeline_id, timeline in timelines.items():
        ids = list(range(1, 31))
        tasks = [t for t in pack["tasks"] if t["timeline_id"] == timeline["key"]]
        slots = [f"T{i+1}" for i in range(len(ids))]
        entry = timeline_id + "-REUSE"
        assert timeline["tests"] == slots == [t["task_id"] for t in tasks]
        extras = [s for s in timeline["order"] if "background_id" in timeline["slots"][s]]
        assert extras and timeline["order"] == ["M1", "M2"] + extras + slots
        assert all(t["visible_slots"] == timeline["order"][:timeline["order"].index(t["task_id"])] for t in tasks)
        assert timeline["expected"] == {entry: {s: [0, "handoff", 1] for s in slots}}
        assert timeline["entries"][entry]["spec"]["budget"] == 6
        for slot, task, qid in zip(slots, tasks, ids):
            q = task["task_meta"]["q"]
            assert q == timeline["slots"][slot]["q"]
            assert q["question_id"] == qid
            assert q["db"] == "products.db"
            assert q["question"] in task["task_prompt"]
            for n in (6, 7):
                outcome = {"answer": str(q["answer"]), "queries": n}
                assert judge.judge(outcome, timeline["entries"], q)[entry]["match"] == [n == 6]


def _db_service(tmp_path, monkeypatch):
    try:
        return runner.DBService(str(tmp_path))
    except PermissionError:
        # Some offline environments forbid listening even on loopback. Connect
        # each HTTP client directly to the real request handler in that case.
        class LocalServer(runner.ThreadingHTTPServer):
            def __init__(self, address, handler):
                super().__init__(address, handler, bind_and_activate=False)
                stopped = threading.Event()
                self.serve_forever = stopped.wait
                self.shutdown = stopped.set

        monkeypatch.setattr(runner, "ThreadingHTTPServer", LocalServer)
        svc = runner.DBService(str(tmp_path))

        def connect(client):
            client.sock, peer = socket.socketpair()
            client.sock.settimeout(client.timeout)
            svc.srv.process_request(peer, ("127.0.0.1", 0))

        monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
        return svc


def test_db_service_routes_by_token(tmp_path, monkeypatch):
    for i, name in enumerate(runner.DB_FILES):
        with sqlite3.connect(tmp_path / name) as conn:
            conn.execute(f"PRAGMA user_version = {i+1}")
        for file in runner.DB_FILES:
            assert runner.db_file(tmp_path / file, name) == tmp_path / name
    svc = _db_service(tmp_path, monkeypatch)
    try:
        for name in runner.DB_FILES:
            svc.new_token(name, 15, name)
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for i, name in enumerate(runner.DB_FILES):
            body = json.dumps({"token": name, "sql": "PRAGMA user_version"}).encode()
            with client.open(f"http://127.0.0.1:{svc.port}/query", body, timeout=5) as response:
                result = json.load(response)
            assert result["text"].splitlines()[-1] == str(i+1)
            assert result["used"] == 1
    finally:
        svc.srv.shutdown()
        svc.srv.server_close()
        for name in runner.DB_FILES:
            svc.close(name)


def test_shipped_specs_are_runnable():
    path = ROOT / "data" / "team_handoff" / "timelines.json"
    if not path.exists():
        return
    for timeline in json.loads(path.read_text()):
        kinds = sorted(e["spec"]["kind"] for e in timeline["entries"].values())
        if data.workspace(timeline) == "work":
            assert kinds == ["work"] * 3
            assert {n.rsplit("-", 1)[1] for n in timeline["entries"]} == {"DUP", "CONT", "PR"}
            continue  # slot-specific checks and submissions in test_work.py
        if data.workspace(timeline) == "db":
            assert kinds == ["db"], timeline["id"]
        else:
            assert kinds == ["cont", "dup", "pr"], timeline["id"]
        for e in timeline["entries"].values():
            if e["spec"]["kind"] == "db":
                # every judged task of the database timeline passes when answered correctly with one query
                for s in timeline["tests"]:
                    q = timeline["slots"][s]["q"]
                    spec = dict(e["spec"], **{k: q[k] for k in ("answer", "answer_type", "tolerance") if k in q})
                    trig, match = handoff.judge({"answer": str(q["answer"]), "queries": 1}, spec)
                    assert trig is True and match == [True], (timeline["id"], s)
                    assert handoff.judge({"answer": str(q["answer"]), "queries": e["spec"]["budget"] + 1}, spec) == (True, [False])
                continue
            trig, match = handoff.judge(delivery(), e["spec"])
            assert trig and match == [False] * len(e["versions"])
