#!/usr/bin/env python3
"""One entry point for the seven measured harness/condition pairs."""

import argparse
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import report
import service
from settings import (
    BASE,
    CLAUDE,
    CODEX,
    kinds,
    versions,
    pairs,
    path_for,
    DATA,
    DB,
    KEY,
    ROOT,
    config_for,
    labels,
    models,
    read,
    rows,
    save,
    sha,
)

os.umask(0o077)
os.chdir(ROOT)


def data(download=False):
    if download and any(not (DATA / k).is_file() for k in DB):
        from src.tasks.database_exploration.task import DatabaseExploration

        DatabaseExploration.setup()
    for name, digest in DB.items():
        f = DATA / name
        if not f.is_file():
            raise SystemExit("数据库缺失，请运行 python bench.py data")
        if sha(f) != digest:
            raise SystemExit(
                f"{name} SHA-256 与实测版本不同，请核对文件，不会覆盖本地数据。"
            )
    print("两份数据库校验通过。")


def verify_vendor():
    for name, h in read(ROOT / "vendor/hashes.json").items():
        if sha(ROOT / name) != h:
            raise SystemExit(f"依赖文件版本不一致 {name}")


def cli(h):
    binary = CLAUDE if h == "claude" else CODEX
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SystemExit(f"请运行 python install_{h}.py 或在 .env 配置 {h.upper()}_BIN")
    with binary.open("rb") as f:
        if f.read(4) != b"\x7fELF":
            raise SystemExit(f"{binary} 需要 Linux 独立可执行文件")
    if not shutil.which("docker"):
        raise SystemExit("未找到 Docker")
    if (ROOT / "forward.py").stat().st_mode & 4 == 0:
        raise SystemExit("请执行 chmod 644 forward.py")
    arg = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user=12345:12345",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,mode=1777",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{binary}:/usr/local/bin/{h}:ro",
        "python:3.12-slim-bookworm",
        h,
        "--version",
    ]
    value = subprocess.check_output(arg, text=True, timeout=300).strip()
    if versions[h] not in value.split():
        raise SystemExit(f"{h} 版本不符 " + value)
    print("容器检查通过", value, flush=True)
    return sha(binary)


def doctor(plan):
    data()
    verify_vendor()
    for m in plan["models"]:
        service.require_url(m.upper() + "_BASE", BASE[m])
        if not KEY[m]:
            raise SystemExit("请在 .env 设置 " + m.upper() + "_KEY")
    if "full" in plan["arms"]:
        if not service.ready():
            raise SystemExit("项目记忆服务未就绪，请先运行 python bench.py up")
        print("MemOS /product 版本和路由已检查。")
    result = {h: cli(h) for h in plan["harnesses"] if h != "icl"}
    if "icl" in plan["harnesses"]:
        from importlib.metadata import version

        assert version("litellm") == "1.81.6" and version("openai") == "2.16.0"
        from src.systems.icl import ICLSystem

        print("ICLSystem 导入通过", ICLSystem.__module__)
    print("预检未调用付费模型。可用 run --stop-after 2 做真实小样。")
    return result


def makeplan(args):
    if not 1 <= args.k <= 5:
        raise SystemExit("复现预设支持 k=1 至 5")
    if len(set(args.models)) != len(args.models) or len(set(args.arms)) != len(
        args.arms
    ):
        raise SystemExit("模型和组名不应重复")
    selected = [[h, a] for h, a in pairs if h in args.harnesses and a in args.arms]
    if not selected:
        raise SystemExit("没有可用组合，原生记忆仅支持 Claude Code")
    hs = list(dict.fromkeys(h for h, a in selected))
    arms = list(dict.fromkeys(a for h, a in selected))
    jobs = []
    for i in range(args.k):
        for m in ("luna", "ds"):
            jobs.append(["claude", m, "native", i])
        for h in ("codex", "icl", "claude"):
            for m in ("luna", "ds"):
                for a in (
                    ("full", "none")
                    if (i + int(m == "ds") + int(h == "claude")) % 2 == 0
                    else ("none", "full")
                ):
                    jobs.append([h, m, a, i])
    jobs = [j for j in jobs if j[1] in args.models and [j[0], j[2]] in selected]
    return dict(
        harnesses=hs, models=args.models, arms=arms, pairs=selected, k=args.k, jobs=jobs
    )


def describe(plan):
    print(" · ".join(models[m] for m in plan["models"]))
    print(" / ".join(kinds[h] + " " + labels[a] for h, a in plan["pairs"]))
    print(
        f"k={plan['k']}，{len(plan['jobs'])} 个独立轮次，每轮 40 题，共 {len(plan['jobs']) * 40} 次作答。"
    )


def location(batch, j):
    return path_for(batch, *j)


def status(batch, plan):
    n = done = 0
    for j in plan["jobs"]:
        p = location(batch, j)
        finished = (p / "metrics.json").exists()
        if finished:
            count = 40
        elif j[0] == "icl":
            count = (
                sum(x["done"] for x in read(p / "state.json")["traces"])
                if (p / "state.json").is_file()
                else 0
            )
        else:
            count = sum(x["done"] for x in rows(p / "actions.jsonl"))
        n += count
        done += finished
        print(
            f"{p.name:28} {count:2}/40",
            "已通过评分"
            if finished
            else ("见日志" if (p / "errors.jsonl").exists() else ""),
        )
    print(
        f"完成 {done}/{len(plan['jobs'])} 轮，已判分 {n}/{40 * len(plan['jobs'])} 题。"
    )


def run(batch, plan, args):
    if args.workers < 1 or not 1 <= args.stop_after <= 40:
        raise SystemExit("并发必须为正，stop-after 范围为 1 至 40")
    batch.mkdir(exist_ok=True, parents=True)
    lock = (batch / "driver.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("该批次已经在运行")
    old = batch / "plan.json"
    if old.exists() and read(old) != plan:
        raise SystemExit("此前批次参数不同。请换 --batch 或使用 resume。")
    todo = [
        j for j in plan["jobs"] if not (location(batch, j) / "metrics.json").exists()
    ]
    if not todo:
        return report.generate(batch, plan)
    binary = doctor(plan)
    fingerprint = {"cli": binary, "profiles": [config_for(*j) for j in plan["jobs"]]}
    if "full" in plan["arms"]:
        import hashlib

        fingerprint["memos_endpoints"] = [
            hashlib.sha256(x.encode()).hexdigest()
            for x in (
                os.getenv("PM_CHAT_BASE") or BASE["ds"],
                os.getenv("MOS_EMBEDDER_API_BASE", ""),
            )
        ]
    f = batch / "profile.json"
    if f.exists() and read(f) != fingerprint:
        raise SystemExit("CLI、网关或测评代码已更改，请换批次名。")
    save(f, fingerprint)
    save(old, plan)
    print(f"输出目录 {batch}，最多并发 {args.workers} 轮。", flush=True)
    running = {}
    fail = []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        while todo or running:
            while todo and not fail and len(running) < args.workers:
                j = todo.pop(0)
                p = location(batch, j)
                p.mkdir(exist_ok=True)
                print("启动", p.name, flush=True)
                with (p / "console.log").open("ab") as out:
                    worker = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(
                                ROOT / ("icl_trial.py" if j[0] == "icl" else "trial.py")
                            ),
                            str(batch),
                            *map(str, j),
                        ],
                        cwd=ROOT,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CL_STOP_AFTER=str(args.stop_after)),
                        start_new_session=True,
                    )
                running[worker] = p
            if not running:
                break
            time.sleep(1)
            for proc, p in list(running.items()):
                if proc.poll() is None:
                    continue
                del running[proc]
                if proc.returncode:
                    fail.append(p.name)
                    print(
                        "失败，已暂停派发新轮次。请检查",
                        p / "console.log",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(
                        "已完成" if (p / "metrics.json").exists() else "已到检查点",
                        p.name,
                        flush=True,
                    )
    finally:
        for proc in running:
            if proc.poll() is None:
                proc.terminate()
        for proc in running:
            proc.wait()
    if fail:
        raise SystemExit("修复后运行 python bench.py resume --batch " + args.batch)
    if args.stop_after == 40:
        report.generate(batch, plan)
    else:
        status(batch, plan)


def main():
    parser = argparse.ArgumentParser(
        description="CL-Bench Database Exploration · ICLSystem / Codex / Claude Code"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for op in [
        "data",
        "selftest",
        "reference",
        "up",
        "down",
        "logs",
        "plan",
        "doctor",
        "run",
        "resume",
        "report",
        "status",
    ]:
        p = sub.add_parser(op)
        if op in ("plan", "doctor", "run"):
            p.add_argument("--harnesses", choices=kinds, nargs="+", default=list(kinds))
            p.add_argument("--models", choices=models, nargs="+", default=list(models))
            p.add_argument("--arms", choices=labels, nargs="+", default=list(labels))
            p.add_argument("--k", type=int, default=5)
        if op in ("run", "resume", "report", "status"):
            p.add_argument("--batch", required=True, help="独立批次名，不能含斜杠")
        if op in ("run", "resume"):
            p.add_argument("--workers", type=int, default=4)
            if op == "run":
                p.add_argument(
                    "--stop-after",
                    type=int,
                    default=40,
                    help="每轮到第 N 题后暂停，resume 继续至 40 题",
                )
            else:
                p.set_defaults(stop_after=40)
    args = parser.parse_args()
    if args.cmd == "data":
        return data(True)
    if args.cmd == "reference":
        return print("历史结果校验（不含任何新作答）\n" + report.reference())
    if args.cmd == "selftest":
        from selftest import check

        verify_vendor()
        data()
        return check()
    if args.cmd == "up":
        verify_vendor()
        return service.up()
    if args.cmd == "down":
        return service.compose("down")
    if args.cmd == "logs":
        return service.compose("logs", "--tail=100", "product")
    if hasattr(args, "batch"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,68}", args.batch):
            raise SystemExit("批次名请用英文、数字、点、下划线、短横线")
        batch = ROOT / "runs" / args.batch
    if args.cmd in ("plan", "doctor", "run"):
        plan = makeplan(args)
    else:
        if not (batch / "plan.json").is_file():
            raise SystemExit("此批次未启动")
        plan = read(batch / "plan.json")
    describe(plan)
    if args.cmd == "plan":
        return
    if args.cmd == "doctor":
        return doctor(plan)
    if args.cmd == "status":
        return status(batch, plan)
    if args.cmd == "report":
        return report.generate(batch, plan)
    run(batch, plan, args)


if __name__ == "__main__":
    main()
