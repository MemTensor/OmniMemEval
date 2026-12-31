"""快照任务环境：每道题一份干净快照 + 官方镜像 + 挂进镜像的 codex、rg。

    python environments/setup_snapshots.py [--classes team_update] [--timelines django-04] [--jobs 4]

做三件事（都可以重复运行，已经做好的会跳过）：
1. environments/bin/codex、environments/bin/rg：从基础镜像里取出静态链接的二进制（先运行 environments/setup_repos.sh）。
2. 拉取用到的官方镜像（data/instances.json 里列出，24 个，共享的层只占一份；DOCKER_HOST 可指向放在大盘上的 docker）。
3. environments/snap/<题号>：这道题基线提交的文件树，只有一个提交（没有历史，避免从 git log 里看出提交条目），
   删掉仓库自带的贡献指南和 .github；镜像里 /testbed 下不归 git 管的文件（编译产物、安装元数据）原样补进来。
"""
import argparse, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from teamstatebench import data as D  # noqa: E402

IMAGE = os.environ.get("TSB_IMAGE", "teamstatebench:1")
VENDOR = "/usr/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl"


def sh(cmd, cwd=None):
    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)


def binaries():
    os.makedirs(f"{HERE}/bin", exist_ok=True)
    for name, src in (("codex", f"{VENDOR}/bin/codex"), ("rg", f"{VENDOR}/codex-path/rg")):
        dst = f"{HERE}/bin/{name}"
        if os.path.exists(dst):
            continue
        r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", IMAGE, src], capture_output=True)
        if r.returncode or len(r.stdout) < 1 << 20:
            sys.exit(f"cannot extract {name} from {IMAGE}: run environments/setup_repos.sh first")
        open(dst, "wb").write(r.stdout); os.chmod(dst, 0o755)
    print("bin ok")


def extras(img):
    """镜像里 /testbed 下不归 git 管的文件，每个镜像取一次。"""
    d = f"{HERE}/cache/extras/" + re.sub(r"[^a-z0-9.-]", "_", img)
    if not os.path.exists(f"{d}/.done"):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        r = subprocess.run(f"docker run --rm {img} bash -c 'cd /testbed && git ls-files --others -z | tar --null -T - -cf -' | tar -x -C {d}", shell=True)
        if r.returncode:
            sys.exit(f"cannot read the untracked files of {img}; is the image complete? (docker pull)")
        open(f"{d}/.done", "w").write("")
    return d


def mirror(repo):
    d = f"{HERE}/cache/{repo.split('/')[1]}.git"
    if not os.path.exists(f"{d}/HEAD"):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        assert subprocess.run(["git", "clone", "-q", "--bare", f"https://github.com/{repo}.git", d]).returncode == 0, "clone " + repo
    return d


def snapshot(iid, meta):
    d = f"{HERE}/snap/{iid}"
    if os.path.exists(f"{d}/.ready"):
        return
    ex = extras(meta["image"]); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    r = subprocess.run(f"git --git-dir {mirror(meta['repo'])} archive {meta['base_commit']} | tar -x -C {d}", shell=True)
    if r.returncode:
        sys.exit(f"git archive failed for {iid} ({meta['base_commit']}); is the mirror complete?")
    sh("find . -iname '*contributing*' -prune -exec rm -rf {} + ; rm -rf .github", d)
    c = "git init -q -b main && git config user.name Project && git config user.email project@example.com && git add -A && git commit -q -m 'Project snapshot'"
    assert sh(c, d).returncode == 0, "snapshot commit " + iid
    sh(f"cd {ex} && find . -mindepth 1 -not -name .done \\( -type f -o -type l \\) | sed 's#^\\.##' >> {d}/.git/info/exclude; cp -an {ex}/. {d}/; rm -f {d}/.done")
    open(f"{d}/.git/info/exclude", "a").write("/.ready\n"); open(f"{d}/.ready", "w").write("")
    print("snap", iid, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--classes", help="逗号分隔的类（默认全部有数据的类）"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timelines", help="只准备指定的时间线，按完整时间线键或短 ID 选择，逗号分隔")
    a = ap.parse_args()
    inst = json.load(open(f"{ROOT}/data/instances.json"))
    classes = a.classes.split(",") if a.classes else sorted(d for d in os.listdir(f"{ROOT}/data") if os.path.isfile(f"{ROOT}/data/{d}/timelines.json"))
    want_timelines = a.timelines.split(",") if a.timelines else None
    need = set()
    for cls in classes:
        for timeline in json.load(open(f"{ROOT}/data/{cls}/timelines.json")):
            if D.workspace(timeline) != "snapshot":
                continue
            if want_timelines and timeline["id"] not in want_timelines and f"{cls}/{timeline['id']}" not in want_timelines:
                continue
            need |= {timeline["slots"][s]["instance_id"] for s in timeline["tests"]}
    binaries()
    images = sorted({inst[i]["image"] for i in need})
    print(len(need), "instances,", len(images), "images")
    for img in images:
        if subprocess.run(["docker", "image", "inspect", img], capture_output=True).returncode:
            assert subprocess.run(["docker", "pull", "-q", img]).returncode == 0, "pull " + img
    for repo in sorted({inst[i]["repo"] for i in need}):
        mirror(repo)
    for img in images:                      # 每个镜像取一次，串行做完再并行建快照
        extras(img)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda i: snapshot(i, inst[i]), sorted(need)))
    print("Snapshot environment ready.")


if __name__ == "__main__":
    main()
