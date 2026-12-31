"""Manage this checkout's private PostgreSQL and native /product stack."""

import hashlib
import os
import secrets
import subprocess
import time
from urllib.parse import urlsplit

from settings import REV, ROOT, S, read, sha
from transport import HTTP


def require_url(name, value):
    u = urlsplit(value)
    if (
        u.scheme not in ("https", "http")
        or not u.hostname
        or u.username
        or u.password
        or u.query
        or u.fragment
    ):
        raise SystemExit(f"请在 .env 中设置 {name}，填写网关地址到 /v1，密钥单独填写")


def command():
    key = hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
    return (
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "-f",
            str(ROOT / "compose.yaml"),
        ]
        + (["-f", str(ROOT / "subnet.yaml")] if os.getenv("KIT_SUBNET") else [])
        + ["-p", "clbench" + key]
    )


def compose(*args, **kwargs):
    env = dict(os.environ, KIT_UID=str(os.getuid()), KIT_GID=str(os.getgid()))
    return subprocess.run(
        command() + list(args), cwd=ROOT, env=env, check=True, **kwargs
    )


def ready():
    if not (S / "service.json").exists():
        return False
    cfg = read(S / "service.json")
    if (cfg["commit"], cfg["model"], cfg["embedding"], cfg["dim"]) != (
        REV,
        "deepseek-v4.1-flash",
        "bge-m3",
        1024,
    ):
        return False
    if cfg["server_files"] != {f.name: sha(f) for f in (ROOT / "server").glob("*.py")}:
        return False
    conn = HTTP("localhost", timeout=3)
    try:
        conn.request("GET", "/openapi.json")
        response = conn.getresponse()
        response.read()
        return response.status == 200
    except OSError:
        return False
    finally:
        conn.close()


def up():
    require_url(
        "PM_CHAT_BASE 或 DS_BASE", os.getenv("PM_CHAT_BASE") or os.getenv("DS_BASE", "")
    )
    require_url("MOS_EMBEDDER_API_BASE", os.getenv("MOS_EMBEDDER_API_BASE", ""))
    if not (os.getenv("PM_CHAT_KEY") or os.getenv("DS_KEY")):
        raise SystemExit("缺少 PM_CHAT_KEY 或 DS_KEY")
    S.parent.mkdir(exist_ok=True, mode=0o700)
    (S / "uds").mkdir(parents=True, exist_ok=True)
    (S / "provider-usage.jsonl").touch(exist_ok=True)
    f = S.parent / "dbpass"
    if not f.exists():
        f.write_text(secrets.token_hex(30))
        # This parent is private. PostgreSQL runs as a separate user inside the container.
        f.chmod(0o444)
    compose("up", "-d", "--build")
    for _ in range(150):
        if ready():
            print("MemOS 66f2fb78 /product 已就绪。数据库和服务均不对外发布端口。")
            return
        time.sleep(1)
    compose("logs", "--tail=35", "product")
    raise SystemExit("MemOS 启动检查未通过")
