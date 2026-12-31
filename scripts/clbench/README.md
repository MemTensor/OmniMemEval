# CL-Bench Database Exploration · 2026-12-30 三 Harness 复测

对应 MemOS project-memory `66f2fb78` 的 2,800 次作答。作答模型为 `deepseek-v4.1-flash-1017` 和 `gpt-6-luna`，每种条件各跑 5 轮，每轮 40 题。一次作答可能含多次模型请求。

| Harness | 条件 | 独立轮次 | 作答次数 |
|---|---|---:|---:|
| ICLSystem | 无记忆、完整项目记忆 | 20 | 800 |
| Codex 0.154.0 | 无记忆、完整项目记忆 | 20 | 800 |
| Claude Code 2.1.333 | 无记忆、原生记忆（有提示）、完整项目记忆 | 30 | 1,200 |
| 合计 | 7 个组合 × 2 个模型 × 5 轮 | 70 | 2,800 |

- **运行复测** 请用本目录下的脚本。模型只使用本次配置的网关。
- **审查当时的实现** 请看 [原始源码快照](original_66f2fb78/README.md) 以及 vendor/ 内两个仓库的固定版本。
- **核对这次的成绩** 请看 [七行主表](reference/本次主表.md) 和 [原始结果工作簿](reference/历史结果.xlsx)。本批次不含后续的无提示原生记忆补测。

## 1. 首次运行

需要 Linux x86_64、Python 3.13 或 3.14（含 venv）、Bash、Docker Engine 和 Compose v2。启动用户应有本机 Docker 权限。建议先用 4 路并发，在本地磁盘留出约 15 GB 可用空间。每个并发轮次都要复制约 400 MB 的 SQLite 库。不要把工作区放在不支持 Unix socket 的网络文件系统上。

解压后进入含本文件的目录。Full 包带两份官方数据库，Code 包在首次安装时从 Hugging Face 下载相同文件。两者的代码和题目一致。两包均需获取 Python 依赖、Docker 镜像及 Codex、Claude Code。脚本不会读取原测评机的模型密钥或个人 Claude 账号。

```bash
cd CLBench-MultiHarness
bash bootstrap.sh --with-cli
# 用编辑器填写 .env，见下一节
.venv/bin/python bench.py plan
```

安装脚本创建 .venv 和 .env，自动下载经 SHA-256 校验的 Codex 和 Claude Code 独立二进制，检查数据并运行无付费调用的自检。已有 Linux 独立二进制时可用 `bash bootstrap.sh`，配置 `CODEX_BIN` 和 `CLAUDE_BIN` 指向相应文件并确保其他用户可执行。CLI 容器内使用非 root 用户。若需要指定 Python，可在安装命令前加 `PYTHON=python3.14`。

**填好配置后，以下命令启动三种 Harness 的七行正式测评，会产生模型用量。** 第一个参数是批次名，第二个参数是并发轮数。最后自动生成 Excel、Markdown 和 CSV。

```bash
bash run_all.sh matrix-k5 4
```

后台运行可用下面的命令。与上面的前台启动二选一。

```bash
nohup bash run_all.sh matrix-k5 4 > matrix-k5.log 2>&1 < /dev/null &
.venv/bin/python bench.py status --batch matrix-k5
```

原批次使用 16 路并发上限，内存不足时延后启动。为便于在不同机器运行，示例用 4 路。资源充足时可用 `bash run_all.sh matrix-k5 16`。

正式结果见 `runs/matrix-k5/report/CLBench.xlsx` 和 `summary.md`。运行中没有完整主表时可用 status 查看已判分题数。上次实验的逐轮数字单独放在 reference，只用于核对。

## 2. 配置自己的模型网关

编辑安装生成的 `.env`，不要把密钥发给别人。请使用能够提供下列模型和协议的网关。每个 BASE 均填写到版本路径，例如 `https://gateway.example.com/v1`，无需追加操作名。服务使用 Bearer 认证。

| 配置项 | 用途 | 协议要求 |
|---|---|---|
| DS_BASE、DS_KEY | deepseek-v4.1-flash-1017 | ICLSystem 走 Chat Completions，Codex 走流式 Responses，Claude Code 走 Messages 并支持流式工具调用 |
| LUNA_BASE、LUNA_KEY | gpt-6-luna | ICLSystem 走 Chat Completions，Codex 走流式 Responses，Claude Code 使用非流式 Messages，带文件工具时需流式 Responses 并返回 response.completed |
| PM_CHAT_BASE、PM_CHAT_KEY | MemOS 抽取模型 deepseek-v4.1-flash | OpenAI Chat Completions，留空的项复用 DeepSeek 配置 |
| MOS_EMBEDDER_API_BASE、MOS_EMBEDDER_API_KEY | bge-m3 | OpenAI Embeddings，1024 维，返回 model=bge-m3 与 usage，免密网关可填 EMPTY |
| CODEX_BIN | Codex 0.154.0 | 默认 bin/codex，仅 Linux 独立二进制 |
| CLAUDE_BIN | Claude Code 2.1.333 | 默认 bin/claude，允许绝对路径，不能是 npm 的脚本包装器 |

作答接口从宿主机访问，抽取和向量接口从 MemOS 容器访问。若后两者在宿主机上，容器应使用可达的宿主机地址，如 `http://host.docker.internal:端口/v1`。上游需要返回真实的模型名和用量。若网关只有 Chat Completions，无法复现完整的三 Harness 组合，但可以指定 --harnesses icl 单跑。

## 3. 建议先跑两题

```bash
source .venv/bin/activate
python bench.py up
python bench.py doctor
python bench.py run --batch pilot --k 1 --workers 2 --stop-after 2
python bench.py status --batch pilot
```

doctor 检查本地数据库、源码、模型地址、容器内 CLI 版本和 MemOS 服务，不消耗模型额度。pilot 使用所填网关，各模型和各组分别跑前两题，共 28 次真实作答。第二题可检查第一题写入的记忆是否已生效。pilot 与正式批次独立。需要把 pilot 跑完时用 `python bench.py resume --batch pilot --workers 2`，会补齐至 560 次作答。

若希望试跑直接作为正式测评的开头，可用 `--k 5 --batch matrix-k5 --stop-after 2`，此时先跑 140 次作答。核查后用同一批次名 resume 即可。

单独复测指定 Harness 时，使用不同的批次名。下列命令每条都能独立运行。涉及 full 时先执行 python bench.py up。只有 Claude Code 支持 native。

```bash
python bench.py run --batch icl-pair --harnesses icl --arms none full --k 5
python bench.py run --batch codex-pair --harnesses codex --arms none full --k 5
python bench.py run --batch claude-triplet --harnesses claude --arms none native full --k 5
python bench.py run --batch one --harnesses icl --models ds --arms none --k 1
```

## 4. 中断、续跑和汇总

```bash
source .venv/bin/activate
python bench.py status --batch matrix-k5
# 服务器重启过或服务已停止时先启动项目记忆服务
python bench.py up
python bench.py resume --batch matrix-k5 --workers 4
python bench.py report --batch matrix-k5
python bench.py down
```

- 同一批次只允许一个调度器。并发只发生在独立轮次间，轮内 40 题严格串行。调低并发不会改变题序。请用新的批次名做独立重复。
- 续跑会跳过整轮已完成的任务，回放已判分轨迹，恢复原生快照或复用该轮已有的项目空间。未判分的中断片段会保存，题目从该题开头重做。有用量回执的请求都计入 Tokens。
- 第一处失败会暂停派发后续轮次，已运行的轮次继续到结束。查看对应目录的 console.log 和 errors.jsonl。若 /product/add 已发出却没收到任务号，程序会拒绝自动重发以防重复写入。先核查服务日志和数据库。无法确认时用新批次重测。
- 保留整个 runs、state 和 Compose 的 PostgreSQL 数据卷。down 停止服务，保留数据卷。不要在复测过程中挪动解压目录，Compose 项目名根据路径生成。
- 复核计分用 rounds.csv、questions.csv。details.csv 提供答对率、Reward 轮间样本标准差、分项 Tokens 和估算费用。CSV 中分数按 0 至 1 保存，Tokens 为整数。Excel 主表以 M 展示用量，同一 Harness 的最优值加粗，费用为两种模型估算合计。

## 5. 常见问题

| 现象 | 处理方法 |
|---|---|
| 缺数据库或无法访问 Hugging Face | 使用 Full 包，或把两份已校验的 .db 放入 vendor/benchmark/data/database_exploration，再执行 python bench.py data |
| pip 镜像找不到固定版本 | 改用有对应版本的镜像，例如在安装命令前设置 PIP_INDEX_URL=https://pypi.org/simple |
| 无法连接 npm | 可在其他机器取得 @openai/codex@0.154.0-linux-x64 及 @anthropic-ai/claude-code-linux-x64@2.1.333 的 .tgz，分别运行 .venv/bin/python install_codex.py 文件路径 和 .venv/bin/python install_claude.py 文件路径 |
| Docker 报 all predefined address pools have been fully subnetted | 在 .env 设置 KIT_SUBNET 为本机未占用的私有网段，重跑 up |
| service 未就绪、embedding 缺失或抽取失败 | 执行 python bench.py logs。核对容器网络、模型权限、返回的 model 和 usage，检查 state/product/.memos/logs |
| CLI 无有效回复或模型不符 | 检查每轮 wire.jsonl 的状态、接口与实际模型，检查 error-*.log。不要改用其他模型冒充原模型 |
| SQL 超时 | 官方 10 秒超时占一次查询预算。检查并发和磁盘负载，保留超时记录 |
| 无法通过状态校验 | 检查 runs 下原始回执与 state/product 日志，不要手改分数或混入历史结果 |

更多细节见 [测评口径与历史结果](METHOD.md)。仅想查看原表时运行 `python bench.py reference`，它不会启动新评测。转发时直接发原 ZIP。运行后的目录里有个人配置、SQL 轨迹、判分答案和原生记忆文件，不宜整目录转发。
