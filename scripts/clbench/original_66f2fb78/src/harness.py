"""Run real CLIs in isolated containers. Forward only model calls, keeping credentials on the host."""

import http.server
import json
import socketserver
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx

import luna_tools
from check_models import base, conn, values

ROOT = Path(__file__).resolve().parent
DSH = ROOT.parent / "harbor/experiments/harness_compare_20260928/dsh-preflight-runtime"
CLI = {
    "codex": ROOT.parent / "NormScope/env/bin/codex",
    "claude": ROOT.parent / "normscope/bin/claude",
}
MODELS = {"ds": "deepseek-v4.1-flash-1017", "luna": "gpt-6-luna"}
ENDPOINT = "http://127.0.0.1:8010"
VERSIONS = {"codex": "0.154.0", "claude": "2.1.333", "dsh": "0.1.7-rc.2"}


def log(path, record):
    with path.open("a") as fp:
        fp.write(json.dumps(dict(ts=time.time(), **record), ensure_ascii=False) + "\n")


def usage(content):
    """Extract billable input/output, including auxiliary requests and cached tokens."""
    records = []
    for line in content.splitlines():
        try:
            if line.startswith(b"data:"):
                line = line[5:].strip()
            if not line.startswith(b"{"):
                continue
            d = json.loads(line)
            records.append(d.get("response") or d.get("message") or d)
            if d.get("type") == "message_delta":
                records.append(d)
        except Exception:
            pass
    model = None
    u = {}
    for d in records:
        if not isinstance(d, dict):
            continue
        if d.get("model"):
            model = d["model"]
        if d.get("usage"):
            u.update(d["usage"])
    info = (u.get("billing_usage") or {}).get("openai_usage") or u
    cached = info.get("cache_read_input_tokens") or (
        info.get("input_tokens_details") or info.get("prompt_tokens_details") or {}
    ).get("cached_tokens", 0)
    total_in = info.get("prompt_tokens") or info.get("input_tokens", 0)
    total_out = info.get("completion_tokens") or info.get("output_tokens", 0)
    if "cache_read_input_tokens" in info and "luna" not in str(model):
        total_in += cached + info.get("cache_creation_input_tokens", 0)
    return dict(actual=model, usage=u, n_in=total_in, n_cached=cached, n_out=total_out)


def events_for_message(payload):
    """Preserve the model identity omitted by the provider's messages stream."""
    data = json.loads(payload)
    events = []

    def emit(name, **fields):
        events.append(
            "event: "
            + name
            + "\ndata: "
            + json.dumps(dict(type=name, **fields))
            + "\n\n"
        )

    emit(
        "message_start",
        message={**data, "content": [], "stop_reason": None, "stop_sequence": None},
    )
    for j, part in enumerate(data["content"]):
        item = part.copy()
        if part["type"] == "text":
            item["text"] = ""
            delta = {"type": "text_delta", "text": part["text"]}
        elif part["type"] == "tool_use":
            item["input"] = {}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(part["input"]),
            }
        elif part["type"] == "thinking":
            item["thinking"] = ""
            delta = {"type": "thinking_delta", "thinking": part["thinking"]}
        else:
            delta = None
        emit("content_block_start", index=j, content_block=item)
        if delta:
            emit("content_block_delta", index=j, delta=delta)
        emit("content_block_stop", index=j)
    emit(
        "message_delta",
        delta=dict(
            stop_reason=data.get("stop_reason"), stop_sequence=data.get("stop_sequence")
        ),
        usage=data["usage"],
    )
    emit("message_stop")
    return "".join(events).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        obj = self.server.owner
        path = self.path.split("?")[0]
        if path not in ("/v1/messages", "/v1/responses", "/v1/chat/completions"):
            return self.reply(404, b"{}", "application/json")
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data["model"] = obj.model
        if obj.label == "ds":
            if path.endswith("messages"):
                data.pop("output_config", None)
            data["thinking"] = {"type": "disabled"}
            data.pop("reasoning_effort", None)
            data.pop("reasoning", None)
        else:
            data.pop("temperature", None)
            if path.endswith("responses"):
                data["reasoning"] = {"effort": "low"}
        if path.endswith("completions") and data.get("stream"):
            data["stream_options"] = {"include_usage": True}
        re_stream = (
            obj.label == "luna" and path.endswith("messages") and data.get("stream")
        )
        if re_stream:
            data["stream"] = False
        adapt_tools = (
            obj.label == "luna"
            and path.endswith("messages")
            and bool(data.get("tools"))
        )
        if adapt_tools:
            data = luna_tools.request(data)
            path = "/v1/responses"
        headers = {
            "Authorization": "Bearer " + values[1 if obj.label == "ds" else 6],
            "anthropic-version": "2023-06-01",
        }
        for i in range(5):
            started = time.time()
            try:
                response = obj.client.post(
                    base + path[3:],
                    headers=headers,
                    json=data,
                    timeout=httpx.Timeout(175, connect=15),
                )
                code = response.status_code
                b = response.content
                mime = response.headers.get("content-type", "application/json")
                info = usage(b)
                if code != 200:
                    try:
                        err = response.json().get("error", {})
                        detail = str(err.get("message", ""))[:250]
                        for secret in values[1:]:
                            if secret:
                                detail = detail.replace(secret, "[redacted]")
                        info["error"] = detail
                    except Exception:
                        pass
            except httpx.HTTPError as exc:
                code = 502
                b = b"{}"
                mime = "application/json"
                info = {"error": type(exc).__name__}
            valid = code != 200 or obj.matches(info.get("actual"))
            log(
                obj.out / "wire.jsonl",
                dict(
                    question=obj.question,
                    action=obj.action,
                    path=path,
                    model=obj.model,
                    status=code,
                    match=valid,
                    duration=round(time.time() - started, 3),
                    attempt=i,
                    **info,
                ),
            )
            if not valid and info.get("actual"):
                obj.wrong = info["actual"]
                return self.reply(
                    400,
                    b'{"error":{"message":"Response model mismatch"}}',
                    "application/json",
                )
            # This same approved route sometimes reports a transient upstream
            # 400 while continuing to serve the exact Luna model. Keep the
            # request, model and credentials identical and bound any retries.
            temporary = (
                code == 400
                and obj.label == "luna"
                and any(
                    msg in info.get("error", "")
                    for msg in (
                        "no credits remaining",
                        "Unsupported parameter:",
                        "temporarily unavailable",
                    )
                )
            )
            if (
                code not in (408, 429, 500, 502, 503, 504, 529) and not temporary
            ) or i == 4:
                if code == 200 and adapt_tools:
                    b, mime = luna_tools.response(b), "application/json"
                if code == 200 and re_stream:
                    b, mime = events_for_message(b), "text/event-stream"
                return self.reply(code, b, mime)
            time.sleep(2**i)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def handle_error(self, *a):
        import traceback

        with (self.owner.out / "transport-error.txt").open("a") as f:
            traceback.print_exc(file=f)


class Harness:
    def __init__(self, out, kind, label, native=False):
        self.kind = kind
        self.label = label
        self.model = MODELS[label]
        self.native = native
        self.out = out.resolve()
        self.name = "cldb-" + uuid.uuid4().hex[:12]
        self.question = 0
        self.action = 0
        self.sid = None
        self.wrong = None
        self.client = conn()
        self.bridge = out.resolve() / "bridge"
        self.bridge.mkdir(parents=True, exist_ok=True)
        self.bridge.chmod(0o755)
        self.sock = self.bridge / "llm.sock"
        self.sock.unlink(missing_ok=True)
        self.server = Server(str(self.sock), Handler)
        self.server.owner = self
        self.sock.chmod(0o666)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def matches(self, model):
        if self.label == "luna":
            return model in ("gpt-6-luna", "gpt-6-luna-2026-09-22")
        return model in (
            self.model,
            "deepseek-v4-1-flash-261017",
            "deepseek-v4-1-flash-economy-261017",
            "deepseek-flash",
        )

    def __enter__(self):
        mounts = [(self.bridge, "/bridge"), (ROOT / "forward.py", "/forward.py")]
        env = {
            "HOME": "/tmp/home",
            "OPENAI_API_KEY": "local",
            "DISABLE_TELEMETRY": "1",
            "TERM": "dumb",
        }
        if self.kind == "dsh":
            mounts.append((DSH, "/dsh"))
            env.update(
                DSH_HOME="/tmp/home/.dsh",
                DSH_TELEMETRY_MODE="DISABLED",
                DSH_TELEMETRY_DISABLED="1",
                PATH="/dsh/node/bin:/dsh/npm/bin:/usr/local/bin:/usr/bin:/bin",
            )
            provider = dict(
                apiKeyEnv="OPENAI_API_KEY",
                api="openai-completions" if self.label == "ds" else "openai-responses",
                baseURL=ENDPOINT + "/v1",
                models=[dict(id=self.model, maxTokens=8192, contextWindow=128000)],
            )
            if self.label == "ds":
                provider["compat"] = dict(
                    thinkingFormat="deepseek", maxTokensField="max_tokens"
                )
            cfg = [
                dict(
                    id="agent-default-model",
                    config=dict(provider="clbench", model=self.model),
                ),
                dict(id="llm-pi-ai", config=dict(providers=dict(clbench=provider))),
                dict(id="session-log-deepseek", config=dict(enabled=False)),
                dict(id="plugin-package-inventory-deepseek", disabled=True),
                dict(id="web-search-deepseek", disabled=True),
                dict(
                    id="tool-web",
                    config=dict(search=False, fetch=False, searchTimeoutMs=60000),
                ),
            ]
            p = self.bridge / "patch.yml"
            p.write_text(json.dumps(cfg))
            p.chmod(0o644)
        else:
            mounts.append((CLI[self.kind], "/usr/local/bin/" + self.kind))
        if self.kind == "claude":
            env.update(
                ANTHROPIC_BASE_URL=ENDPOINT,
                ANTHROPIC_API_KEY="local",
                CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                DISABLE_AUTOUPDATER="1",
                CLAUDE_CONFIG_DIR="/tmp/home/.claude",
                CLAUDE_CODE_DISABLE_AUTO_MEMORY="0" if self.native else "1",
                CLAUDE_CODE_MAX_RETRIES="2",
                CLAUDE_CODE_SUBAGENT_MODEL=self.model,
            )
            for key in [
                "MODEL",
                "SMALL_FAST_MODEL",
                "DEFAULT_HAIKU_MODEL",
                "DEFAULT_SONNET_MODEL",
                "DEFAULT_OPUS_MODEL",
            ]:
                env["ANTHROPIC_" + key] = self.model
        if self.kind == "codex":
            env.update(CODEX_HOME="/tmp/home/.codex")
        args = [
            "docker",
            "run",
            "--rm",
            "-d",
            "--name",
            self.name,
            "--network",
            "none",
            "--read-only",
            "--init",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=180",
            "--memory=1600m",
            "--cpus=2",
            "--user=12345:12345",
            "--tmpfs",
            "/tmp:rw,exec,mode=1777,size=384m",
            "--tmpfs",
            "/workspace:rw,mode=1777,size=64m",
            "-w",
            "/workspace",
        ]
        for k, v in env.items():
            args.extend(["-e", k + "=" + v])
        for src, dst in mounts:
            args.extend(["-v", str(src) + ":" + dst + ":ro"])
        args.extend(
            [
                "python:3.12-slim-bookworm",
                "sh",
                "-c",
                "mkdir -p /tmp/home/.codex /tmp/home/.claude/projects/-workspace/memory; exec python /forward.py",
            ]
        )
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
        return self

    def __exit__(self, *args):
        if self.native:
            from native_audit import probe

            probe(self.name, self.out)
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        self.server.shutdown()
        self.server.server_close()
        self.client.close()
        self.sock.unlink(missing_ok=True)

    def reset(self, index):
        self.question = index
        self.action = 0
        self.sid = None
        if not self.native:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    self.name,
                    "sh",
                    "-ec",
                    "rm -rf /tmp/home; mkdir -p /tmp/home/.codex; find /workspace -mindepth 1 -delete",
                ],
                check=True,
            )

    def ask(self, text):
        self.action += 1
        if self.kind == "codex":
            cmd = [
                "codex",
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--disable",
                "memories",
                "--sandbox",
                "read-only",
                "-m",
                self.model,
                "-c",
                'model_provider="clbench"',
                "-c",
                'model_providers.clbench={name="clbench",base_url="'
                + ENDPOINT
                + '/v1",env_key="OPENAI_API_KEY",wire_api="responses",supports_websockets=false}',
                "-c",
                "features.shell_tool=false",
                "-c",
                'model_reasoning_effort="low"',
            ]
            if self.sid:
                cmd += ["resume", self.sid]
            cmd += ["-"]
        elif self.kind == "claude":
            cmd = [
                "claude",
                "-p",
                "--model",
                self.model,
                "--verbose",
                "--output-format",
                "stream-json",
                "--tools",
                "Read,Write,Edit" if self.native else "",
                "--permission-mode",
                "acceptEdits",
                "--strict-mcp-config",
            ]
            if self.sid:
                cmd += ["--resume", self.sid]
        else:
            cmd = [
                "dsh",
                "--profile",
                "headless",
                "--patch",
                "/bridge/patch.yml",
                "--json",
            ]
            if self.sid:
                cmd += ["--session-id", self.sid]
        r = subprocess.run(
            ["docker", "exec", "-i", self.name] + cmd,
            input=text.encode(),
            capture_output=True,
            timeout=360,
        )
        raw = r.stdout.decode(errors="replace")
        err = r.stderr.decode(errors="replace")
        if self.wrong:
            raise RuntimeError("Response model mismatch: " + self.wrong)
        result = ""
        for line in raw.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            t = event.get("type")
            if t == "thread.started":
                self.sid = event["thread_id"]
            elif t == "item.completed" and event["item"].get("type") == "agent_message":
                result = event["item"]["text"]
            elif t == "session":
                self.sid = event["sessionId"]
            elif t == "final":
                result = event.get("text", "")
            elif t == "result" and not event.get("is_error"):
                result = event.get("result", "")
            if event.get("session_id"):
                self.sid = event["session_id"]
        if r.returncode or not result or not self.sid:
            (self.out / f"error-{self.question}-{self.action}.log").write_text(
                err + "\n" + raw
            )
            raise RuntimeError(
                f"{self.kind} exited {r.returncode}, no usable reply; see log"
            )
        return result


if __name__ == "__main__":
    import sys

    kind, model = sys.argv[1:3]
    dest = ROOT / "run" / ("test-" + kind + "-" + model)
    with Harness(dest, kind, model) as h:
        h.reset(1)
        print(kind, model, h.ask("Respond only with the word HELLO. Do not use tools."))
        print(
            kind,
            model,
            h.ask("Repeat the same word as before and add 123. Do not use tools."),
        )
