"""Run one memory system with the paper protocol and score the same selection."""
from __future__ import annotations

from contextlib import ExitStack
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from . import data, metrics, paper, runtime, score, study_io, usage
from .study_io import require, write_json

ERRORS = (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, subprocess.CalledProcessError)


def select(root, ids, category):
    pack, selected = paper.plan(root, ids)
    if category:
        kind = data.KIND[category]
        selected = [t for t in selected if any(k == kind for row in t["expected"].values()
                                               for _, k, _ in row.values())]
        require(selected, f"No selected timeline has {category} checks.")
    return pack, selected


def configuration(args):
    args.workers = 1 if args.workers is None else args.workers
    require(args.workers > 0, "Use a positive worker count.")
    key = args.memory
    plugin = None
    if key in paper.CONFIGS:
        conf = paper.CONFIGS[key]
        require(not args.name, "Use --output to separate runs of the same preset.")
    else:
        plugin = Path(key).resolve()
        require(plugin.suffix == ".py" and plugin.is_file(),
                "Choose a key from tsb paper plan or provide a .py adapter.")
        key = args.name or plugin.stem
        require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key) and key not in paper.CONFIGS,
                "Use --name with a unique, simple adapter name distinct from the paper keys.")
        conf = paper.Config(key, "plugin:" + study_io.checksum(plugin), "custom")
    return key, conf.with_models(key, args.model, args.memory_model, args.embedding_model), plugin


def preview(selected, category, name, conf, folder, workers):
    tasks = sum(len(t["tests"]) for t in selected)
    checks = [(t["id"], slot, kind) for t in selected for row in t["expected"].values()
              for slot, (_, kind, _) in row.items()]
    profile = "paper preset" if conf == paper.CONFIGS.get(name) else "custom configuration"
    print(f"{name} / {profile} / {conf.environment} environment / workers: {workers}")
    for role, model in conf.models(name).items():
        print(f"  {role.title():10} {model or 'not used'}")
    unit = "timeline" if len(selected) == 1 else "timelines"
    print(f"{len(selected)} {unit}, {tasks} distinct tasks, {len(checks)} checks")
    if category:
        focus = [c for c in checks if c[2] == data.KIND[category]]
        print(f"{category}: {len(set(focus))} tasks, {len(focus)} checks within the complete timelines")
    print(f"Output: {folder}", flush=True)


def managed_run(args, root, conf, plugin, selected, pending):
    key = args.config
    values = runtime.settings(root)
    routes = runtime.provider_routes(values)
    db_url = values.get("HINDSIGHT_API_DATABASE_URL")
    if conf.environment == "hindsight":
        require(db_url, "Set HINDSIGHT_API_DATABASE_URL to a dedicated pgvector database.")
    env = runtime.child_env()
    address = runtime.docker_bridge(env)
    python = runtime.prepare(root, pending, None if plugin else conf, env)
    models = conf.models(key)
    namespace = "tsb-" + uuid.uuid4().hex
    env["TSB_ATTEMPT_NAMESPACE"] = namespace
    meter = usage.GatewayMeter()
    try:
        with ExitStack() as stack:
            api = stack.enter_context(runtime.gateway(
                root, address, routes, conf.model, env, conf.environment == "rag",
                memory_model=models["memory"], embedding_model=models["embedding"], meter=meter))
            if conf.environment in ("hindsight", "everos"):
                stack.enter_context(runtime.service(root, conf.environment, python, env, db_url))
            cmd = [str(python), "-m", "teamstatebench", "run", "--memory", str(plugin or key),
                   "--gateway", api, "--workers", str(args.workers), "--output", str(args.work.resolve()),
                   "--timelines", ",".join(t["id"] for t in selected)]
            for role, model in models.items():
                if model:
                    cmd += [f"--{role}-model", model]
            if plugin:
                cmd += ["--name", key]
            if args.category:
                cmd += ["--category", args.category]
            if args.retry_incomplete:
                cmd += ["--resume"]
            result = subprocess.run(cmd, cwd=root, env=env)
            require(result.returncode == 0, "Evaluation stopped. Check the error above before retrying.")
    finally:
        # Wait for the services to stop. Attach costs only to this worker's attempt,
        # even when it failed or another launcher was started on the same directory.
        for manifest in (args.work / key).glob("attempt-*/manifest.json"):
            if paper.read(manifest)["namespace"] == namespace:
                write_json(manifest.with_name("gateway-usage.json"), dict(namespace=namespace, **meter.rows))
                break


def run(args, root):
    key, conf, plugin = configuration(args)
    args.config, args.model, args.root = key, conf.model, root
    args.work = Path(args.work) if args.work else Path("outputs") / (args.category or "")
    folder = args.work / key
    pack, selected = select(root, args.timelines, args.category)
    child = args.gateway and os.getenv("TSB_MANAGED_GATEWAY") == "1"
    if not child or args.plan:
        preview(selected, args.category, key, conf, folder, args.workers)
    if args.plan:
        return
    require(args.gateway is None or args.gateway.strip(), "Provide an explicit gateway URL or omit --gateway.")
    require(not any(c.isspace() for c in str(folder.resolve())), "Use an output path without spaces.")
    require(not folder.is_symlink(), "Use a dedicated output folder.")
    pending = selected
    if folder.exists() or args.retry_incomplete:
        require(args.retry_incomplete, f"{folder} already exists. Use another --output or --resume.")
        require(any(folder.glob("attempt-*")), f"No attempts to resume in {folder}.")
        previous = paper.collect(folder, key, pack, selected, paper.fingerprint(root),
                                 config=conf, category=args.category)
        pending = [t for t in selected if t["id"] not in previous]
    if not pending:
        print("Already complete. Verifying saved results.")
    elif args.gateway:
        # Also the entry point inside the selected SDK's isolated Python environment.
        paper.run(args, pack, selected, paper.fingerprint(root), plugin=plugin, config=conf)
    else:
        managed_run(args, root, conf, plugin, selected, pending)
    if not child:
        summarize(root, folder)


def execute(args, root):
    try:
        run(args, root)
    except ERRORS as exc:
        sys.exit(f"run: {exc}")


def verified_points(root, folder):
    attempts = sorted(folder.glob("attempt-*"))
    require(attempts, f"No attempts in {folder}.")
    manifest = paper.read(attempts[0] / "manifest.json")
    key = manifest["key"]
    conf = paper.CONFIGS.get(key)
    if conf is None:
        require(re.fullmatch(r"plugin:[0-9a-f]{64}", manifest["adapter"]), "Unrecognized adapter.")
        conf = paper.Config(key, manifest["adapter"], "custom")
    models = manifest.get("models")
    require(isinstance(models, dict), "Verify older runs with the checkout that produced them.")
    conf = conf.with_models(key, models["task"], models["memory"], models["embedding"])
    category = manifest.get("category")
    pack, selected = select(root, ",".join(manifest["selection"]), category)
    done = paper.collect(folder, key, pack, selected, paper.fingerprint(root), config=conf, category=category)
    require(len(done) == len(selected), f"Incomplete run: {len(done)}/{len(selected)} timelines verified.")
    points = [p for t in selected for p in done[t["id"]]]
    return manifest, conf, points


def summarize(root, folder):
    manifest, conf, points = verified_points(root, folder)
    category = manifest.get("category")
    count = len(manifest["selection"])
    unit = "timeline" if count == 1 else "timelines"
    print(f"{conf.label} / {conf.model} / {count} verified {unit}")
    if category:
        points = [p for p in points if p["kind"] == data.KIND[category]]
    print(f"{'Category':24} {'Tasks':>6} {'SR':>8} {'PS':>8}")
    rows = []
    for kind, title in [*score.PAPER_CLASSES.items(), (None, "Overall")]:
        if not kind and category:
            continue
        subset = [p for p in points if not kind or p["kind"] == kind]
        if subset:
            sr, ps = metrics.paper_rates(subset)
            n = len(metrics.task_scores(subset))
            print(f"{title:24} {n:6} {score.display_rate(sr):>8} {score.display_rate(ps):>8}")
            rows.append(dict(category=title, tasks=n, sr=float(sr), ps=float(ps)))
    costs = usage.resources(folder)
    summary = {k: manifest[k] for k in ("key", "models", "selection", "signature", "run_signature")}
    summary.update(category=category, scores=rows, **costs)
    write_json(folder / "summary.json", summary)
    tmp = folder / "scores.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category", "tasks", "sr", "ps"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder / "scores.csv")
    for role, counters in costs["usage"].items():
        tokens = counters["total_tokens"] if counters else None
        print(f"{role.title()} tokens: {tokens if tokens is not None else 'unknown'}")
    print(f"Execution time: {costs['elapsed_seconds']} s" if costs["elapsed_seconds"] is not None
          else "Execution time: unknown")
    print(f"Saved {folder / 'summary.json'} and {folder / 'scores.csv'}")


def report(args, root, folder):
    try:
        require(not (args.name or args.model or args.diagnostics or args.out),
                "For verified runs use tsb score <method-directory> without legacy overrides.")
        summarize(root, folder)
    except ERRORS as exc:
        sys.exit(f"score: {exc}")
