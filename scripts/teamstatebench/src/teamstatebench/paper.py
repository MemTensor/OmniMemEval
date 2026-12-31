"""Reproduce the main comparison on the released timelines, one configuration per process."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from . import data as D, protocol, runner, score, study_env, systems
from .config import CONFIGS, FAMILIES, EMBEDDING, MEMORY, MEMORY_MODEL, MODELS, Config
from .progress import Progress
from .study_io import checksum, prompt_record, require, turn_evidence, write_json

DEEPSEEK = MODELS["deepseek"]
FORMAT = "tsb-paper-v1"


def fingerprint(root):
    """Bind attempts to the same pack, office workspaces, adapters and runner."""
    paths = []
    for directory, patterns in {
        "data": ["*.json", "*.jsonl", "*.gz"],
        "src/teamstatebench": ["*.py"],
        "environments/work": ["*.md", "*.csv"],
        "environments": ["gateway_proxy.py", "paper_inputs.json", "image/Dockerfile", "image/team.pth", "dbq", "setup*.py", "setup*.sh"],
        "scripts": ["memory_service.py", "setup_paper.sh", "run_paper.sh"],
        "memory": ["*.py", "grep_history"],
        "configs": ["*.json"],
        "environments/requirements": ["*.txt", "*.constraints"],
    }.items():
        for pattern in patterns:
            base = root / directory
            paths.extend(base.glob(pattern) if directory in ("environments", "scripts") else base.rglob(pattern))
    manifest = {p.relative_to(root).as_posix(): checksum(p) for p in paths if p.is_file()}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def plan(root, short_ids=None):
    pack = D.load(root / "data")
    issues = D.check(pack)
    require(not issues, f"Invalid data pack: {issues[:3]}")
    timelines = D.execution_timelines(pack)
    counts = Counter(kind for t in timelines for row in t["expected"].values() for _, kind, _ in row.values())
    require((len(timelines), sum(len(t["tests"]) for t in timelines)) == (36, 205)
            and counts == {"handoff": 173, "recall": 120, "update": 180, "personal": 148},
            "The paper command requires the 36-timeline release.")
    for c in CONFIGS.values():
        pins = root / "environments/requirements" / (c.environment + ".txt")
        require(pins.is_file(), f"Missing environment for {c.label}: {pins}")
        if c.adapter.endswith(".py"):
            require((root / "memory" / c.adapter).is_file(), f"Missing adapter {c.adapter}")
    if short_ids is not None:
        ids = [s.strip() for s in short_ids.split(",")]
        selected = [t for t in timelines if t["id"] in ids]
        require(len(ids) == len(set(ids)) == len(selected),
                "Use unique short timeline IDs. Both scoring views of shared tasks must be included.")
        timelines = selected
    return pack, timelines


def configure(directory, namespace, memory_model=MEMORY_MODEL, embedding_model=EMBEDDING):
    # Never inherit memory from a different method or from a dry run.
    os.environ.update(TSB_NS=namespace, TSB_MEM_DIR=str(directory / "memory"),
                      TSB_LLM=memory_model, TSB_EMB=embedding_model,
                      TSB_EMB_DIMS=str(MEMORY["embedding_dimensions"]), TSB_TOPK=str(MEMORY["top_k"]),
                      MEM0_TELEMETRY="false", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
                      LITELLM_LOCAL_MODEL_COST_MAP="True", HF_HUB_OFFLINE="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      RAYON_NUM_THREADS="2", POLARS_MAX_THREADS="2", NUMEXPR_MAX_THREADS="1")
    grep = MEMORY["grep"]
    os.environ.update(BCRL_GREP_MAX_MATCHES=str(grep["max_matches"]), BCRL_GREP_CHARS=str(grep["chars"]),
                      BCRL_GREP_LINE_CHARS=str(grep["line_chars"]), BCRL_GREP_TIMEOUT=str(grep["timeout"]),
                      BCRL_TOOL_CHARS=str(grep["tool_chars"]))
    os.environ.setdefault("TSB_BASE_URL", "http://127.0.0.1:8765/v1")
    os.environ.setdefault("TSB_API_KEY", "local")


def make_system(root, key):
    spec = CONFIGS[key].adapter
    if spec == "oracle":
        return systems.NoMemory()
    if not spec.endswith(".py"):
        return systems.get(spec)
    if key == "mem0":
        # This must precede Mem0's first construction, including in worker threads.
        sys.path.append(str(root / "memory"))
        from _study import mem0_chunks
        mem0_chunks.install()
    return systems.load(str(root / "memory" / spec))


class PaperRunner(runner.Runner):
    """The joint study protocol with public timeline keys and private local receipts."""

    progress = None

    def advance(self, timeline):
        status = super().advance(timeline)
        if self.progress:
            self.progress.timeline(timeline["id"], status == "done")
        return status

    def write(self, timeline, slot, msgs):
        super().write(timeline, slot, msgs)
        write_json(Path(self.work, "writes", timeline["key"], slot + ".json"),
                   {"messages": len(msgs), "chars": sum(len(text) for _, text in msgs)})

    def query(self, timeline, slot, task):
        started = time.monotonic()
        answer = super().query(timeline, slot, task)
        write_json(Path(self.work, timeline["key"], slot, "query.json"),
                   {"seconds": time.monotonic() - started, "chars": len(answer)})
        return answer

    def codex(self, image, mounts, cwd, prompt, out, cname, timeout, env=None, retries=0):
        # One submitted delivery. Do not turn an exhausted gateway error into a scored empty task.
        reply, timed_out = super().codex(image, mounts, cwd, prompt, out, cname, timeout, env, retries=0)
        evidence = turn_evidence(out, timed_out)
        evidence["input"] = prompt_record(Path(out).parent, prompt)
        write_json(Path(out).with_name("evidence.json"), evidence)
        return reply, timed_out

    def run_test(self, timeline, slot):
        folder = Path(self.work, timeline["key"], slot)
        require(not folder.exists(), f"Refusing to overwrite {folder}")
        started = time.monotonic()
        try:
            result = super().run_test(timeline, slot)
            write_json(folder / "receipt.json", {f: checksum(folder / f) for f in
                                                 ("result.json", "turn.jsonl", "evidence.json", "query.json")})
        except Exception as exc:
            if self.progress:
                self.progress.task(timeline["id"], slot, False)
            write_json(folder / "failure.json", {"exception": type(exc).__name__,
                                                 "seconds": time.monotonic() - started})
            raise
        if self.progress:
            self.progress.task(timeline["id"], slot, True)
        return result


def read(path):
    return json.loads(path.read_bytes())


def read_timeline(directory, key, timeline, prompts, pack, *, config=None):
    """Refuse foreign results, missing writes and partial trajectories."""
    points = []
    location = timeline["key"]
    if key not in ("none", "oracle"):
        state = read(directory / "state" / (location + ".json"))
        steps = D.steps(timeline)
        require(type(state["step"]) is int and 0 <= state["step"] <= len(steps)
                and state["score_classes"] == timeline.get("score_classes", [timeline["class"]]),
                f"Invalid state {location}")
        if state["step"] < len(steps):
            raise FileNotFoundError(f"Unfinished timeline {location}")
        for action, slot in steps:
            if action == "write":
                require((directory / "writes" / location / (slot + ".json")).is_file(),
                        f"Missing write {location}/{slot}")
    for slot in timeline["tests"]:
        folder = directory / location / slot
        receipt = read(folder / "receipt.json")
        for name in ("turn.jsonl", "result.json", "evidence.json", "query.json"):
            require(checksum(folder / name) == receipt[name], f"Changed {folder / name}")
        result = read(folder / "result.json")
        expected = (timeline["id"], timeline["class"], slot, key, (config or CONFIGS[key]).model, prompts[location, slot])
        require(tuple(result[k] for k in ("timeline", "class", "slot", "system", "model", "task")) == expected,
                f"Foreign delivery {folder}")
        require(result["score_classes"] == timeline.get("score_classes", [timeline["class"]])
                and timeline["entries"].keys() <= result["verdict"].keys(), f"Missing verdicts in {folder}")
        if key in ("none", "oracle"):
            history = ""
            if key == "oracle":
                history = (systems.db_oracle_text(pack["sessions"][D.session_key(timeline)])
                           if D.workspace(timeline) == "db" else systems.oracle_text(timeline, slot))
            require(result["inject"] == history.replace(chr(0), ""), f"Wrong control context {folder}")
        msg = protocol.task_message(D.workspace(timeline), timeline["repo"], timeline["slots"][slot]["name"],
                                    result["task"], result["inject"], oracle=key == "oracle")
        evidence = turn_evidence(folder / "turn.jsonl", result["timed_out"])
        evidence["input"] = {"sha256": hashlib.sha256(msg.encode()).hexdigest(),
                             "observed_cli": True, "bytes": len(msg.encode())}
        require(evidence == read(folder / "evidence.json"), f"Invalid turn or prompt {folder}")
        points.extend(score.points_for_result(timeline, slot, result))
    return points


def run_signature(signature, key, config, selection, category):
    """Bind all model roles and the scoring view to the protocol fingerprint."""
    payload = [signature, key, config.adapter, config.models(key), selection, category, runner.IMAGE]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def collect(directory, key, pack, selected, signature, *, config=None, category=None):
    """Take at most one full trajectory per timeline across append-only attempts."""
    prompts = {(t["timeline_id"], t["task_id"]): t["task_prompt"] for t in pack["tasks"]}
    ids = [t["id"] for t in selected]
    conf = config or CONFIGS[key]
    expected = run_signature(signature, key, conf, ids, category)
    attempts = sorted(directory.glob("attempt-*"))
    accepted = {}
    for attempt in attempts:
        manifest = read(attempt / "manifest.json")
        require((manifest["format"], manifest["signature"], manifest["key"], manifest["model"],
                 manifest["selection"], manifest["adapter"], manifest["image"], manifest.get("category"),
                 manifest.get("models"), manifest.get("run_signature")) ==
                (FORMAT, signature, key, conf.model, ids, conf.adapter, runner.IMAGE, category,
                 conf.models(key), expected),
                f"Incompatible data, code, selection or configuration in {attempt}. "
                "Use the original checkout and options to score or resume this run.")
        require(manifest["scheduled"] == [i for i in ids if i not in accepted],
                f"Repeated or missing timeline in {attempt}")
        for t in selected:
            if t["id"] in accepted:
                continue
            try:
                accepted[t["id"]] = read_timeline(attempt, key, t, prompts, pack, config=conf)
            except FileNotFoundError:
                # Incomplete timelines may be retried, never silently dropped from a table.
                continue
    return accepted


def check_env(root, timelines):
    missing = runner.preflight(None, str(root / "data"), [t["id"] for t in timelines])
    if not missing:
        missing = study_env.input_errors(root, timelines)
    require(not missing, "Fix the environment before running:\n  " + "\n  ".join(missing))


def run(args, pack, selected, signature, *, plugin=None, config=None):
    key = args.config
    category = getattr(args, "category", None)
    if config is not None:
        conf = config
    elif plugin:
        require(key not in CONFIGS, "Use a distinct name for a custom adapter.")
        conf = Config(key, "plugin:" + checksum(plugin), "custom", args.model)
    else:
        conf = CONFIGS[key]
    require(args.workers > 0, "Use a positive worker count.")
    require(__debug__, "Python optimization disables study assertions. Unset PYTHONOPTIMIZE.")
    url = urlsplit(args.gateway)
    require(url.scheme in ("http", "https") and url.hostname and url.path.endswith("/v1")
            and not (url.query or url.fragment or url.username or url.password)
            and not re.search(r'["\\\s]', args.gateway), "Specify a gateway URL ending in /v1 without credentials.")
    root = args.work.resolve() / key
    if root.exists() and not args.retry_incomplete:
        raise ValueError(f"{root} already exists. Use a fresh --work or --retry-incomplete.")
    previous = collect(root, key, pack, selected, signature, config=conf, category=category)
    ids = [t["id"] for t in selected if t["id"] not in previous]
    if not ids:
        print(f"{conf.label} already complete.")
        return
    check_env(args.root, [t for t in selected if t["id"] in ids])
    attempt = root / f"attempt-{len(list(root.glob('attempt-*'))) + 1:04d}"
    namespace = os.environ.get("TSB_ATTEMPT_NAMESPACE") if os.getenv("TSB_MANAGED_GATEWAY") == "1" else None
    namespace = namespace or "tsb-" + uuid.uuid4().hex
    if conf.environment == "rag":
        os.environ.setdefault("TSB_BASE_URL", "http://127.0.0.1:8765/rag/v1")
    configure(attempt, namespace, conf.memory_model, conf.embedding_model)
    attempt.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = dict(format=FORMAT, key=key, model=conf.model, adapter=conf.adapter, namespace=namespace,
                    started=time.time(), workers=args.workers, signature=signature, image=runner.IMAGE,
                    selection=[t["id"] for t in selected], scheduled=ids)
    manifest["models"] = conf.models(key)
    manifest["run_signature"] = run_signature(signature, key, conf, manifest["selection"], category)
    if category:
        manifest["category"] = category
    write_json(attempt / "manifest.json", manifest)
    started = time.monotonic()
    success = False
    try:
        system = systems.load(str(plugin)) if plugin else make_system(args.root, key)
        try:
            job = PaperRunner(system, key, attempt, conf.model, gateway=args.gateway,
                              workers=args.workers, max_containers=args.workers, oracle=key == "oracle",
                              data_root=str(args.root / "data"), only=ids)
            job.progress = Progress(selected, previous, key in ("none", "oracle"))
            success = job.run()
        finally:
            if hasattr(system, "close"):
                system.close()
    finally:
        write_json(attempt / "finished.json", {"ok": success, "finished": time.time(),
                                              "elapsed_seconds": round(time.monotonic() - started, 3)})
    accepted = collect(root, key, pack, selected, signature, config=conf, category=category)
    require(success and len(accepted) == len(selected),
            f"{len(accepted)}/{len(selected)} complete. Check failures and retry with --retry-incomplete.")
    print(f"{conf.label}: {len(accepted)} verified timelines under {root}")


def report(args, pack, selected, signature):
    rows = {}
    methods = [args.config] if args.config else list(CONFIGS)
    for key in methods:
        records = collect(args.work.resolve() / key, key, pack, selected, signature)
        missing = [t["id"] for t in selected if t["id"] not in records]
        require(not missing, f"{key} is incomplete ({len(missing)} missing timelines, first {missing[0:1]}).")
        rows[CONFIGS[key].label] = [p for t in selected for p in records[t["id"]]]
    families = {title: [CONFIGS[k].label for k in keys] for title, keys in FAMILIES.items()}
    print(f"{len(selected)} timelines, {sum(len(t['tests']) for t in selected)} distinct tasks per method")
    print(score.paper_table(rows, families))


def execute(args):
    try:
        pack, selected = plan(args.root, args.timelines)
        signature = fingerprint(args.root)
        if args.action == "plan":
            print(f"{len(selected)} timelines, {sum(len(t['tests']) for t in selected)} distinct tasks, "
                  f"{sum(len(row) for t in selected for row in t['expected'].values())} checks per method")
            print("Protocol SHA-256:", signature)
            for key, c in CONFIGS.items():
                print(f"{key:10} {c.label:25} {c.model:28} {c.environment:12} {c.adapter}")
        elif args.action == "check-env":
            check_env(args.root, selected)
            print(f"Prepared inputs verified for {len(selected)} timelines.")
        elif args.action == "run":
            run(args, pack, selected, signature)
        else:
            report(args, pack, selected, signature)
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as e:
        sys.exit(f"paper: {e}")


def register(subparsers, root):
    p = subparsers.add_parser("paper", help="plan, execute and verify the paper configurations")
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("plan", "check-env", "run", "score"):
        q = sub.add_parser(name)
        q.set_defaults(f=execute, root=Path(root))
        q.add_argument("--timelines", help="comma-separated short IDs for a separate subset run")
        if name in ("run", "score"):
            q.add_argument("--work", type=Path, default=Path("work/paper"))
        if name == "run":
            q.add_argument("config", choices=CONFIGS)
            q.add_argument("--gateway", default="http://host.docker.internal:8765/v1")
            q.add_argument("--workers", type=int, default=1)
            q.add_argument("--retry-incomplete", action="store_true",
                           help="new attempt, new memory, only timelines without a complete trajectory")
        elif name == "score":
            q.add_argument("--config", choices=CONFIGS, help="report one configuration instead of all 15")
