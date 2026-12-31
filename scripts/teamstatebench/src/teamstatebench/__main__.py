"""Evaluate cross-user memory on collaborative tasks.

  tsb run --memory bm25 --plan                  Preview tasks and model routes
  tsb run --memory bm25 --workers 4             Run the full benchmark
  tsb score outputs/bm25                        Verify and score the run
  tsb run --memory bm25 --category team_handoff Run one category
  tsb run --memory my_memory.py                 Run your own adapter
  tsb paper plan                                List the paper presets
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import data as D
from . import protocol, score, systems
from .config import DEFAULT_MODEL, ROOT as PROJECT_ROOT

ROOT = str(PROJECT_ROOT)
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")


def _classes(a):
    avail = D.list_classes(DATA)
    if not getattr(a, "classes", None):
        return avail
    out = []
    for x in a.classes.split(","):
        x = x.strip()
        if x not in D.CLASSES:
            sys.exit(f"unknown class {x!r} (classes: {', '.join(D.CLASSES)})")
        if x not in avail:
            sys.exit(f"no data for {x} (available: {', '.join(avail)})")
        out.append(x)
    return out


def _timeline(d, timeline_id):
    if timeline_id in d["timelines"]:
        return d["timelines"][timeline_id]
    hits = [timeline for timeline in d["timelines"].values() if timeline["id"] == timeline_id]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        sys.exit(f"{timeline_id} is ambiguous: {', '.join(timeline['key'] for timeline in hits)}; write the full key, e.g. {hits[0]['key']}")
    sys.exit(f"no such timeline: {timeline_id} (use `show <class>/<timeline>`)")


def _system(spec):
    if spec in ("none", "bm25", "long-context"):
        try:
            return systems.get(spec), spec
        except ImportError as exc:
            sys.exit(str(exc))
    try:
        return systems.load(spec), os.path.splitext(os.path.basename(spec))[0]
    except (FileNotFoundError, TypeError, ImportError) as e:
        sys.exit(f"cannot load system plugin: {e}")
    except Exception as e:                      # the plugin's own create() raised
        sys.exit(f"cannot load system plugin ({type(e).__name__}: {e}); try dryrun first: "
                 f"python -m teamstatebench dryrun --memory {spec} --classes team_update --timelines team_update/click-11")


def cmd_info(a):
    d = D.load(DATA, _classes(a))
    print(f"{'class':22s} {'timelines':>9s} {'frozen':>7s} {'tasks':>6s} {'points':>7s} {'write chars':>12s}")
    fmt = "{:22s} {:9d} {:7d} {:6d} {:7d} {:12d}"
    total_points = 0
    for cls, r in d["classes"].items():
        slots = [s for row in r["sessions"].values() for s in row["slots"]]
        points = sum(len(e) for timeline in r["timelines"] for e in timeline["expected"].values())
        chars = sum(len(c) for s in slots for _role, c in D.slot_messages(s))
        row = [len(r["timelines"]), len(slots), len(r["tasks"]), points, chars]
        total_points += points
        print(fmt.format(cls, *row))
    plan = D.execution_timelines(d)
    frozen = [s for t in plan for s in d["sessions"][t["key"]]["slots"]]
    print(fmt.format("distinct total", len(plan), len(frozen), sum(len(t["tests"]) for t in plan),
                     total_points, sum(len(c) for s in frozen for _, c in D.slot_messages(s))))
    print("Update and Personal Interference use one answer per shared task.")
    print("\n(write chars = frozen sessions only; the sessions of judged tasks are produced during the run and written back.)")


def cmd_show(a):
    d = D.load(DATA)
    timeline = _timeline(d, a.timeline)
    row = d["sessions"][D.session_key(timeline)]
    frozen = {s["slot"]: s for s in row["slots"]}
    print(f"{timeline['key']}  difficulty: {timeline.get('difficulty', 'standard')}  repo: {timeline['repo']}\n")
    print("Entries:")
    for n, x in timeline["entries"].items():
        for i, v in enumerate(x["versions"]):
            print(f"  {n} v{i}: {v}")
    print("\nOrder:")
    for kind, slot in D.steps(timeline):
        s = timeline["slots"][slot]
        if kind == "test":
            exp = ", ".join(f"{n}=v{e[slot][0]}({e[slot][1]})" for n, e in timeline["expected"].items() if slot in e)
            print(f"  test  {slot}  {s['date']} {s['name']}   points: {exp}")
        elif slot in frozen:
            m = D.slot_messages(frozen[slot])
            print(f"  write {slot}  {s['date']} {s['name']} ({'maintainer' if s['member'] == 'A' else 'member'})  {len(frozen[slot]['turns'])} turns, {len(m)} messages, {sum(len(c) for _r, c in m)} chars")
        else:
            print(f"  write {slot}  (session of the judged task above, produced by the evaluated system)")


def cmd_messages(a):
    d = D.load(DATA)
    timeline = _timeline(d, a.timeline)
    row = d["sessions"][D.session_key(timeline)]
    s = next((x for x in row["slots"] if x["slot"] == a.slot), None)
    if not s:
        sys.exit(f"{a.slot} is not a frozen session (frozen: {', '.join(x['slot'] for x in row['slots'])})")
    for sid, batch in protocol.write_units(f"{timeline['id']}-{a.slot}", D.slot_messages(s)):
        print(f"════ write(timeline_id={timeline['key']!r}, session_id={sid!r}, date={s['date']!r})  {len(batch)} messages, {sum(len(c) for _r, c in batch)} chars")
        for role, text in batch:
            t = text if a.full or len(text) <= 400 else text[:400] + f" … ({len(text)} chars total)"
            print(f"── {role}\n{t}")


def cmd_dryrun(a):
    """No containers: replay frozen sessions in order into the system and query at every judged task.
    The judged tasks' own sessions (which need a real agent) are not written back, so a real run returns more."""
    d = D.load(DATA, _classes(a))
    oracle = a.memory == "oracle"
    sys_, name = (None, "oracle") if oracle else _system(a.memory)
    only = a.timelines.split(",") if a.timelines else None
    if only and (miss := [x for x in only if not any(timeline["id"] == x or timeline["key"] == x for timeline in d["timelines"].values())]):
        sys.exit(f"no such timeline: {', '.join(miss)}")
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    n_w = n_q = chars = 0
    t0 = time.time()
    prompts = {(t["timeline_id"], t["task_id"]): t["task_prompt"] for t in d["tasks"]}
    for timeline in D.execution_timelines(d, only):
        row = d["sessions"][D.session_key(timeline)]
        frozen = {s["slot"]: s for s in row["slots"]}
        for kind, slot in D.steps(timeline):
            if kind == "write" and slot in frozen and not oracle:
                messages = systems.frozen_messages(sys_, frozen[slot])
                n_w += systems.write_session(sys_, timeline["key"], f"{timeline['id']}-{slot}",
                                             frozen[slot]["date"], messages)
                chars += sum(len(c) for _r, c in messages)
            elif kind == "test":
                if oracle:
                    text = (systems.db_oracle_text(d["sessions"][D.session_key(timeline)]) if D.workspace(timeline) == "db"
                            else systems.oracle_text(timeline, slot))
                else:
                    text = systems.query_memory(sys_, timeline["key"], prompts[timeline["key"], slot])
                n_q += 1
                if out:
                    out.write(json.dumps({"timeline": timeline["key"], "slot": slot, "inject": text}, ensure_ascii=False) + "\n")
                print(f"{timeline['key']} {slot}: injected {len(text)} chars", flush=True)
    print(f"\n{name}: {n_w} writes ({chars} chars), {n_q} queries, {time.time() - t0:.0f}s")


def cmd_run(a):
    from . import launch
    return launch.execute(a, Path(ROOT))


def cmd_score(a):
    if not os.path.isdir(a.workdir):
        sys.exit(f"no such directory: {a.workdir} (results live in work/<name>/<class>/<timeline>/<task>/)")
    folder = Path(a.workdir).resolve()
    if any(folder.glob("attempt-*")):
        from . import launch
        return launch.report(a, Path(ROOT), folder)
    if (folder / "manifest.json").exists() or folder.name.startswith("attempt-"):
        sys.exit("Score the method folder, not an individual attempt.")
    d = D.load(DATA)
    pts, tasks = score.points_from_work(d, a.workdir)
    if not pts:
        sys.exit("no results under this directory (expected work/<name>/<class>/<timeline>/<task>/result.json)")
    name = a.name or os.path.basename(os.path.normpath(a.workdir))
    models = {t["model"] for t in tasks if t.get("model")}
    if len(models) > 1:
        sys.exit("more than one task model in this run")
    model = a.model or next(iter(models), DEFAULT_MODEL)
    P, T = {name: [dict(p, c=name) for p in pts]}, {name: [dict(t, c=name) for t in tasks]}
    ran = {p["cls"] for p in pts}
    ref = os.path.join(RESULTS, model + ".json")
    if os.path.exists(ref) and not a.alone:
        RP, RT = score.load_published(ref, classes=ran)          # compare on the same classes only
        P.update({k: v for k, v in RP.items() if k != name})
        T.update({k: v for k, v in RT.items() if k != name})
    n_done = len(tasks)
    n_all = len({(t["id"], slot) for t in d["timelines"].values() if t["class"] in {v for row in tasks for v in row["score_classes"]} for slot in t["tests"]})
    print(f"\n### {name} ({n_done} / {n_all} judged tasks)" + (f", compared with local references for {model}" if len(P) > 1 else "") + "\n")
    print(score.paper_table(P))
    if a.diagnostics:
        print("\nAdditional diagnostics (R pools checks, PS averages tasks)\n")
        print(score.completion_table(pts), "\n")
        print(score.table(P, T, names={name: f"**{name}**"}, total=n_all))
    if n_done < n_all:
        print(f"\nnote: only {n_done} / {n_all} tasks finished; rates are over the finished tasks and are not comparable to full runs.")
    if a.out:
        json.dump({"model": model, "points": P[name], "tasks": T[name]}, open(a.out, "w"), ensure_ascii=False)
        print(f"\npoints written to {a.out}")


def cmd_check(a):
    from . import selfcheck
    sys.exit(selfcheck.main(DATA))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsb", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("info", help="show dataset counts"); p.add_argument("--classes"); p.set_defaults(f=cmd_info)
    p = sp.add_parser("show", help="inspect the sessions of one timeline"); p.add_argument("timeline"); p.set_defaults(f=cmd_show)
    p = sp.add_parser("messages", help="inspect the messages for a session"); p.add_argument("timeline"); p.add_argument("slot"); p.add_argument("--full", action="store_true"); p.set_defaults(f=cmd_messages)
    sp.add_parser("check", help="check the dataset and scoring protocol").set_defaults(f=cmd_check)
    for name, fn in (("dryrun", cmd_dryrun), ("run", cmd_run)):
        p = sp.add_parser(name, help="run a preset or custom adapter" if name == "run"
                          else "replay frozen inputs for debugging")
        if name == "run":
            p.add_argument("--memory", required=True, metavar="KEY_OR_FILE",
                           help="paper key (tsb paper plan) or a .py adapter")
            models = p.add_argument_group("model selection")
            models.add_argument("--task-model", "--model", dest="model", metavar="ID",
                                help="task agent via Responses (default: preset)")
            models.add_argument("--memory-model", metavar="ID", help="memory LLM via Chat Completions")
            models.add_argument("--embedding-model", metavar="ID", help="vector encoder via Embeddings")
            scope = p.add_argument_group("selection and execution")
            scope.add_argument("--category", choices=D.CLASSES, help="score this category on complete timelines")
            scope.add_argument("--timelines", help="comma-separated short timeline IDs")
            scope.add_argument("--plan", action="store_true", help="preview without setup or model calls")
            scope.add_argument("--workers", type=int, help="parallel timelines (default: 1)")
            scope.add_argument("--output", "--work", dest="work", metavar="DIR",
                               help="output parent (default: outputs/ or outputs/<category>/)")
            scope.add_argument("--resume", "--retry-incomplete", dest="retry_incomplete", action="store_true",
                               help="keep complete timelines and restart incomplete ones with fresh memory")
            scope.add_argument("--name", help="override the file stem for a custom adapter")
            scope.add_argument("--gateway", help="container gateway URL for manually prepared runs")
        else:
            p.add_argument("--memory", required=True, help="plugin file path or none / bm25 / oracle / long-context")
            p.add_argument("--classes", help="comma-separated class filter")
            p.add_argument("--out")
            p.add_argument("--timelines", help="comma-separated short IDs or full timeline keys")
        p.set_defaults(f=fn)
    p = sp.add_parser("score", help="verify saved outputs and report SR and PS"); p.add_argument("workdir"); p.add_argument("--name"); p.add_argument("--model")
    p.add_argument("--alone", action="store_true", help="print only this row"); p.add_argument("--out"); p.set_defaults(f=cmd_score)
    p.add_argument("--diagnostics", action="store_true", help="also show legacy timeline, task and check rates")
    from . import paper
    paper.register(sp, ROOT)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
