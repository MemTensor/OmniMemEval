"""Check one WR-09 task per TeamStateBench preset using its own SDK and model routes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from .team_sample import HISTORY, ROOT, TASK, TIMELINE, selection
else:
    from team_sample import HISTORY, ROOT, TASK, TIMELINE, selection

from teamstatebench import metrics, paper, runtime, score, usage
from teamstatebench.config import CONFIGS
from teamstatebench.study_io import require, write_json


def run_task(key, directory, endpoint, config):
    """Run in the preset's interpreter. Keep this separate from full-run manifests."""
    timeline = selection()
    paper.configure(directory, "sample-" + uuid.uuid4().hex, config.memory_model,
                    config.embedding_model)
    adapter = paper.make_system(ROOT, key)
    control = key in ("none", "oracle")
    try:
        runner = paper.PaperRunner(
            adapter, key, directory, config.model, gateway=endpoint, workers=1,
            max_containers=1, oracle=key == "oracle", data_root=ROOT / "data", only=[TIMELINE],
        )
        if not control:
            for slot in HISTORY:
                runner.write_frozen(timeline, slot)
        result = runner.run_test(timeline, TASK)
        folder = directory / timeline["key"] / TASK
        evidence = paper.read(folder / "evidence.json")
        require(evidence["completed"] and evidence["input"]["observed_cli"]
                and not result["timed_out"] and not result["empty"], "Incomplete Codex task")
        require(result["model"] == config.model, "Unexpected task model")
        require(bool(result["inject"].strip()) == (key != "none"), "Unexpected context")
        points = score.points_for_result(timeline, TASK, result)
        require(len(points) == 3, "Unexpected WR-09/T1 checks")
        if not control:
            runner.write_own(timeline, TASK, result, folder / "turn.jsonl")
        sr, ps = metrics.paper_rates(points)
        report = dict(
            preset=key, models=config.models(key), task=f"{timeline['key']}/{TASK}",
            history=[] if control else HISTORY, injected_chars=len(result["inject"]),
            checks=points, sr=float(sr), ps=float(ps), usage=evidence["usage"],
            written_back=not control,
        )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()
    write_json(directory / "sample.json", report)


def launch(key, conf, path, python, address, routes, database):
    """Keep upstream credentials on the host, outside the SDK and task container."""
    models = conf.models(key)
    env = runtime.child_env()
    env["TSB_TOOL_BIND"] = address
    meter = usage.GatewayMeter()
    path.mkdir(mode=0o700)
    with (path / "run.log").open("wb") as log:
        try:
            with ExitStack() as stack:
                endpoint = stack.enter_context(runtime.gateway(
                    ROOT, address, routes, conf.model, env, conf.environment == "rag",
                    memory_model=models["memory"], embedding_model=models["embedding"],
                    meter=meter,
                ))
                if key in ("hindsight", "everos"):
                    stack.enter_context(runtime.service(ROOT, key, python, env, database))
                command = [str(python), "-B", str(Path(__file__).resolve()), "--worker",
                           key, str(path), endpoint, conf.model]
                subprocess.run(command, check=True, cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT)
        finally:
            write_json(path / "gateway-usage.json", meter.rows)
    return paper.read(path / "sample.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--memory", nargs="+", required=True, choices=list(CONFIGS))
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--task-model", help="Override the task model for every selected preset")
    parser.add_argument("--memory-model", help="Override the model for presets using memory chat")
    parser.add_argument("--embedding-model", help="Override the model for presets using embeddings")
    parser.add_argument("--output", type=Path, help="New directory for these samples")
    parser.add_argument("--plan", action="store_true", help="Preview without Docker or API calls")
    args = parser.parse_args(argv)
    if args.parallel < 1 or len(set(args.memory)) != len(args.memory):
        parser.error("Use positive parallelism and select each preset once")
    configs = {}
    for key in args.memory:
        base = CONFIGS[key]
        roles = base.models(key)
        configs[key] = base.with_models(key, args.task_model,
                                        args.memory_model if roles["memory"] else None,
                                        args.embedding_model if roles["embedding"] else None)
    if len({(c.adapter, c.model) for c in configs.values()}) != len(configs):
        parser.error("Choose only one long-context preset per task model")
    timeline = selection()
    print(f"{len(args.memory)} task(s), one WR-09/T1 per preset. Short history M1-M6, "
          "except for the two controls.", flush=True)
    for key in args.memory:
        print(key, configs[key].models(key), flush=True)
    if args.plan:
        return 0

    values = runtime.settings(ROOT)
    routes = runtime.provider_routes(values)
    database = values.get("HINDSIGHT_API_DATABASE_URL")
    if "hindsight" in args.memory and not database:
        parser.error("Hindsight requires a dedicated HINDSIGHT_API_DATABASE_URL")
    env = runtime.child_env()
    address = runtime.docker_bridge(env)
    if args.output:
        output = args.output.resolve()
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        parent = ROOT / "outputs"
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="sample-", dir=parent))
    print(f"Paid single-task checks under {output}", flush=True)

    # Install shared SDK environments once, before parallel workers can race on them.
    interpreters = {}
    for key in args.memory:
        config = configs[key]
        if config.environment not in interpreters:
            interpreters[config.environment] = runtime.prepare(ROOT, [timeline], config, env)

    def check(key):
        folder = output / key
        try:
            result = launch(key, configs[key], folder, interpreters[configs[key].environment],
                            address, routes, database)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"{key} failed ({type(exc).__name__}). See {folder}/run.log", file=sys.stderr)
            return False
        print(f"{key} completed. SR {result['sr']:.2f}, PS {result['ps']:.2f}, "
              f"injected {result['injected_chars']} characters.", flush=True)
        return True

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = list(pool.map(check, args.memory))
    return 0 if all(results) else 1


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 6 and sys.argv[1] == "--worker" and os.getenv("TSB_MANAGED_GATEWAY") == "1":
        _, _, key, directory, endpoint, task_model = sys.argv
        config = CONFIGS[key]._replace(model=task_model, memory_model=os.environ["TSB_LLM"],
                                       embedding_model=os.environ["TSB_EMB"])
        run_task(key, Path(directory), endpoint, config)
    else:
        try:
            sys.exit(main())
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            sys.exit(f"Sample setup failed. {error}")
