# MemOS 单题验证

[English](./samples.md)

以下命令会产生**付费调用**。每个基准只跑一题，一题可能发出多次模型请求。
任务执行和记忆抽取均使用 `qwen3.8-flash`，本地 Ollama 使用
`qwen3-embedding:0.6b` 生成 1,024 维向量。单题结果与[历史成绩](./results_zh.md)分开保存。

## 本地服务

从仓库根目录开始，使用 Linux x86-64、Docker、Python 3.12 和 3.13，并启动 Ollama。
将 `OPENAI_API_BASE` 设为以 `/v1` 结尾的 HTTPS 地址，通过密钥管理工具导出
`OPENAI_API_KEY`。网关须支持 Chat Completions 和流式 Responses，返回实际模型名与用量。
使用新的数据库和空闲端口。输出包含智能体轨迹和答案，请妥善保管。

```bash
umask 077
root="$PWD"
out="$(mktemp -d)"
export PROJECT_DB_PORT=25930 PROJECT_DB_NAME=sample SAMPLE_PORT=25931
export PROJECT_DB_PASSWORD="$(python3.12 -c 'import secrets; print(secrets.token_hex(24))')"
export OLLAMA_API_BASE=http://127.0.0.1:11434/v1
export MEMOS_PRODUCT_URL="http://127.0.0.1:$SAMPLE_PORT/product"
ollama pull qwen3-embedding:0.6b
python3.12 -m venv "$out/service"
"$out/service/bin/pip" install --no-deps -r scripts/clbench/server/requirements.txt
pg="$(docker run -d -p "127.0.0.1:$PROJECT_DB_PORT:5432" \
  -e POSTGRES_DB="$PROJECT_DB_NAME" -e POSTGRES_PASSWORD="$PROJECT_DB_PASSWORD" \
  -v "$root/scripts/clbench/server/init.sql:/docker-entrypoint-initdb.d/init.sql:ro" \
  pgvector/pgvector:pg17)"
until docker exec "$pg" pg_isready -h 127.0.0.1 -U postgres -d sample; do sleep 1; done
(cd "$out" && exec service/bin/python "$root/scripts/collaborative_memory/sample_server.py") \
  >"$out/server.log" 2>&1 &
server=$!
echo "$out"
curl -fsS --retry 30 --retry-connrefused --retry-delay 2 "http://127.0.0.1:$SAMPLE_PORT/health"
```

服务使用 [MemOS](../../scripts/clbench/vendor/MemOS/) `66f2fb78` 的项目记忆插件，
仅在本机开放评测用的状态查询和强制整理接口。启动失败时检查 `server.log`。
健康检查成功后，在同一终端继续执行。

## TeamStateBench

选取 WR-09/T1 之前的 M1–M6 六段工作会话，省略中间的 X 干扰会话。原版评测程序
检索上下文、启动 Codex，按三个检查点评分并回写本次任务。Linux 下临时网关
绑定容器能访问的 Docker 私有网桥地址。限制访问范围为该网桥。虚拟机环境下请改用
容器可达的宿主机地址和相应的本地监听地址。

```bash
docker build -t "${TSB_IMAGE:-teamstatebench:1}" scripts/teamstatebench/environments/image
export TSB_GATEWAY_BIND="$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')"
export TSB_GATEWAY_HOST="$TSB_GATEWAY_BIND" TSB_DISABLE_THINKING=1
"$out/service/bin/python" scripts/collaborative_memory/team_sample.py --output "$out/team"
```

查看 `team/summary.json` 中的模型输入验证、用量、SR、PS 和回写状态。
`team/checks.json` 记录逐项判定，`team/responses.json` 记录模型回执。

## CL-Bench

使用默认题序的第一题（种子 42，轮次索引 0）。[ICLSystem](../../scripts/clbench/vendor/benchmark/src/systems/icl/system.py)
从空空间开始，在 `products.db` 临时副本上查询。判分后写入交互与反馈，再用原题回查记忆。
回查不进行第二次作答，也无法测量对下一题的帮助。

```bash
python3.13 -m venv "$out/clenv"
"$out/clenv/bin/pip" install -r scripts/clbench/requirements.txt requests
(cd scripts/clbench && "$out/clenv/bin/python" bench.py data)
"$out/clenv/bin/python" scripts/collaborative_memory/cl_sample.py --output "$out/cl"
```

已有原版数据库时可跳过数据准备命令，执行采样脚本时传入 `--db /path/to/products.db`，
脚本会校验 SHA-256。查看 `cl/cl_result.json` 中的 SQL 查询次数、正误、得分和召回长度。
`cl/cl_requests.jsonl` 记录模型用量，`cl/cl_verdict.json` 在写入前保存已判分的交互。

## 验证与停止服务

分别检查两个采样目录的 `project.jsonl`，核对空间和任务 ID、Episode 阶段 5（`DONE`）、
写入回执和召回数量。检索已写入的数据前，客户端还会检查主题整理后有无待处理的 Episode 或暂存项。
`providers.jsonl` 记录记忆服务的模型名和用量。跑通的任务也可能得零分。
如果写入中断，先按任务 ID 核查状态，再决定是否重新运行。

以下命令停止采样服务并保留输出目录和数据库。

```bash
kill "$server"
docker stop "$pg"
```
