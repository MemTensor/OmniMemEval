"""Host-only setup and short-lived services for 'tsb run --memory'."""
from __future__ import annotations

import contextlib
import http.client
import ipaddress
import os
from pathlib import Path
import platform
import runpy
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from . import data, paper, runner
from .config import EMBEDDING, MEMORY_MODEL
from .study_io import require


ROUTES = {"OPENAI": "/v1/responses", "MEMORY": "/v1/chat/completions", "EMBEDDING": "/v1/embeddings"}
ALIASES = {"MEMORY": "UPSTREAM_CHAT", "EMBEDDING": "UPSTREAM_EMBEDDING"}
SETTINGS = {prefix + suffix for prefix in (*ROUTES, *ALIASES.values()) for suffix in ("_API_KEY", "_BASE_URL")}
SETTINGS.add("HINDSIGHT_API_DATABASE_URL")


def settings(root):
    """Read literal assignments only. Never evaluate a shell file or print secrets."""
    path = root / ".env"
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            name, value = name.strip(), value.strip()
            if sep and name in SETTINGS:
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                values[name] = value
    values.update({k: os.environ[k] for k in SETTINGS if k in os.environ})
    return values


def provider_routes(values):
    routes = {}
    for prefix, path in ROUTES.items():
        # A route is one credential pair. Never combine a URL with a key from another alias.
        if prefix in ALIASES and not (values.get(prefix + "_BASE_URL") or values.get(prefix + "_API_KEY")):
            prefix = ALIASES[prefix]
        url = values.get(prefix + "_BASE_URL", "").rstrip("/")
        key = values.get(prefix + "_API_KEY", "")
        if prefix != "OPENAI" and not (url or key):
            continue
        require(url and key, f"Set {prefix}_BASE_URL and {prefix}_API_KEY in .env or the environment.")
        parts = urlsplit(url)
        require(parts.hostname and parts.path.endswith("/v1") and
                (parts.scheme == "https" or (parts.scheme == "http" and
                 parts.hostname in ("localhost", "127.0.0.1", "::1"))) and
                not (parts.username or parts.password or parts.query or parts.fragment) and
                not any(c.isspace() for c in url + key),
                f"Check {prefix}_BASE_URL (HTTPS ending in /v1, or localhost) and {prefix}_API_KEY.")
        routes[path] = (url.removesuffix("/v1"), key)
    return routes.pop("/v1/responses"), routes


def child_env():
    return {k: v for k, v in os.environ.items()
            if k not in SETTINGS and not k.startswith("UPSTREAM_") and
            k not in ("TSB_MANAGED_GATEWAY", "TSB_ATTEMPT_NAMESPACE", "GATEWAY_TOKEN", "TSB_API_KEY")}


def docker_bridge(env):
    require(sys.platform == "linux" and platform.machine() == "x86_64",
            "Live runs need Linux x86-64. Use --plan to inspect a selection on this host.")
    require(__debug__, "Unset PYTHONOPTIMIZE for live runs.")
    require(shutil.which("docker"), "Docker is required for live runs.")
    address = subprocess.check_output(
        ["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
        env=env, text=True).strip()
    ip = ipaddress.IPv4Address(address)
    require(ip.is_private and not (ip.is_unspecified or ip.is_loopback or ip.is_link_local or ip.is_reserved),
            "Use a local, private Docker bridge for the managed gateway.")
    return address


def prepare(root, selected, config, env):
    """Use the study setup scripts, limiting snapshots to the selected timelines."""
    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=root, env=env)

    require(Path(runner.ENV).resolve() == (root / "environments").resolve(),
            "Unset TSB_ENV for automatic setup or use the manual paper commands.")
    require(not any(c.isspace() for c in str(root)), "Use a checkout path without spaces.")
    python = Path(sys.executable)
    if config:
        name = config.environment
        python = root / "work/venvs" / name / "bin/python"
        ready = python.parent.parent / ".tsb-ready"
        pins = (root / "environments/requirements").glob(name + ".*")
        sources = [root / "scripts/setup_paper.sh", *pins]
        if not python.is_file() or not ready.is_file() or any(p.stat().st_mtime > ready.stat().st_mtime for p in sources):
            run("bash", "scripts/setup_paper.sh", name)
    kinds = {data.workspace(t) for t in selected}
    if "repo" in kinds and any(not (root / "environments/repos" / r / ".git/tsb_ready").exists()
                                for r in ("click", "jinja")):
        for r in ("click", "jinja"):
            folder = root / "environments/repos" / r
            require(not folder.exists() or (folder / ".git/tsb_ready").is_file(),
                    f"Found an unmarked checkout at {folder}. Move it aside before setup.")
        run("bash", "environments/setup_repos.sh")
    elif subprocess.run(["docker", "image", "inspect", runner.IMAGE], env=env, capture_output=True).returncode:
        run("docker", "build", "-t", runner.IMAGE, "environments/image")
    if kinds & {"snapshot", "db"}:
        for t in selected:
            if data.workspace(t) == "snapshot":
                for slot in t["tests"]:
                    path = root / "environments/snap" / t["slots"][slot]["instance_id"]
                    require(not path.exists() or (path / ".ready").is_file(),
                            f"Found an incomplete snapshot at {path}. Move it aside before setup.")
        run(str(python), "environments/setup_snapshots.py", "--timelines", ",".join(t["id"] for t in selected))
    if "db" in kinds and not os.environ.get("TSB_DB_PATH"):
        run("bash", "environments/setup_db.sh")
    paper.check_env(root, selected)
    return python


@contextlib.contextmanager
def gateway(root, address, routes, model, env, rag=False, *, memory_model=MEMORY_MODEL,
            embedding_model=EMBEDDING, meter=None):
    """Bind only to the Docker bridge and give children a one-run proxy token."""
    proxy = runpy.run_path(str(root / "environments/gateway_proxy.py"))
    proxy["ALLOWED"]["/v1/responses"] = {model}
    proxy["ALLOWED"]["/v1/chat/completions"] = {memory_model} if memory_model else set()
    proxy["ALLOWED"]["/v1/embeddings"] = {embedding_model} if embedding_model else set()
    token = secrets.token_urlsafe(32)
    with proxy["gateway"]((address, 0), *routes, token=token) as server:
        server.meter = meter
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://{address}:{server.server_port}"
        local = base + ("/rag/v1" if rag else "/v1")
        env.update(TSB_BASE_URL=local, TSB_API_KEY=token, GATEWAY_TOKEN=token,
                   TSB_LLM=memory_model or MEMORY_MODEL, TSB_EMB=embedding_model or EMBEDDING,
                   TSB_MANAGED_GATEWAY="1", OPENAI_API_KEY=token, OPENAI_BASE_URL=local)
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, (env.get(key), "localhost", "127.0.0.1", address)))
        try:
            yield base + "/v1"
        finally:
            server.shutdown()
            thread.join()


def wait_for_service(proc, port):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        require(proc.poll() is None, "Memory service exited during startup.")
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
            try:
                conn.request("GET", "/health")
                if 200 <= conn.getresponse().status < 300:
                    return
            except (OSError, http.client.HTTPException):
                pass
        time.sleep(1)
    raise RuntimeError("Memory service did not become ready within 180 seconds.")


@contextlib.contextmanager
def service(root, name, python, env, db_url):
    """Manage only the process group we create. PostgreSQL stays user-managed."""
    port = {"hindsight": 8898, "everos": 8011}[name]
    ports = [port, port + 1] if name == "hindsight" else [port]
    for p in ports:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", p))
    child = env.copy()
    if name == "hindsight":
        child["HINDSIGHT_API_DATABASE_URL"] = db_url
    env[name.upper() + "_URL"] = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([str(python), "scripts/memory_service.py", name,
                             "--memory-model", env["TSB_LLM"], "--embedding-model", env["TSB_EMB"]], env=child,
                            cwd=root, start_new_session=True)
    try:
        wait_for_service(proc, port)
        yield
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
