# Collaborative Memory Evaluation（协作记忆评测）

[English](./README.md) · [文档索引](../README_zh.md)

## 概述

这条评测线考查智能体如何利用先前工作中的信息。可根据任务之间发生的变化选择基准。

| Benchmark | 评测对象 | 主要指标 |
|---|---|---|
| [TeamStateBench](../../scripts/teamstatebench/README.md) | 接续同事的工作，沿用或更新团队规范，将个人例外限定在适用范围内 | 任务完成率（SR）、任务进度分（PS） |
| [CL-Bench](../../scripts/clbench/README.md) | 在 Database Exploration 任务中复用先前的 SQL 经验，适应数据库结构变化 | Reward、答对率、Token 用量 |

以下各段命令均从 OmniMemEval 仓库根目录使用 Bash 运行。两个基准分别使用独立的 Python 环境和配置文件。
安装下方依赖后，可先通过[快速开始](#快速开始)查看评测计划，无需调用模型。

## 环境与配置

### TeamStateBench

使用 Python 3.12 和 `uv`。真实评测需要专用的 Linux x86-64 主机、Docker、Git 和 curl，仓库路径不能包含空格。

```bash
uv sync --directory scripts/teamstatebench --python 3.12 --frozen
cp -n scripts/teamstatebench/.env.example scripts/teamstatebench/.env
```

真实评测前在 `scripts/teamstatebench/.env` 中填写 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。
任务模型需要支持流式 Responses，地址以 `/v1` 结尾。
如需为 Chat Completions 和 Embeddings 分别配置服务，可设置 `MEMORY_*` 和 `EMBEDDING_*` 对应的地址与密钥。
未配置的服务沿用任务模型的提供方。详见[模型路由](../../scripts/teamstatebench/docs/commands.md#model-routes)和[适配器依赖](../../scripts/teamstatebench/README.md#supported-memory-systems)。

### CL-Bench

使用带 `venv` 的 Python 3.13 或 3.14。若选择 3.14，请将下文的 `python3.13` 统一替换为 `python3.14`。
以下命令安装预览 CL-Bench 评测计划所需的依赖。
真实评测的其余依赖由[安装脚本](../../scripts/clbench/bootstrap.sh)在准备数据时安装。

```bash
python3.13 -m venv scripts/clbench/.venv
scripts/clbench/.venv/bin/python -m pip install python-dotenv==1.2.1
cp -n scripts/clbench/.env.example scripts/clbench/.env
```

完整对照实验需要 Linux x86-64、Docker Engine、Compose v2 及支持 Unix socket 的本地文件系统。
调用模型前按[配置模板](../../scripts/clbench/.env.example)填写 `scripts/clbench/.env`，服务地址以 `/v1` 结尾。

| 配置项 | 用途 |
|---|---|
| `DS_BASE`、`DS_KEY` 和 `LUNA_BASE`、`LUNA_KEY` | 作答模型。ICLSystem 使用 Chat Completions，Codex 使用流式 Responses，Claude Code 使用 Messages。GPT-6-Luna 的原生文件工具还需支持流式 Responses。 |
| `PM_CHAT_BASE`、`PM_CHAT_KEY` | MemOS 通过 Chat Completions 生成记忆。留空的项沿用 DeepSeek 配置。 |
| `MOS_EMBEDDER_API_BASE`、`MOS_EMBEDDER_API_KEY` | MemOS 使用 `bge-m3` 生成 1,024 维向量，服务需返回模型标识和用量。 |

宿主机访问作答模型。MemOS 容器需要能访问记忆生成和向量服务。请将凭据分别保存在两个基准的本地 `.env` 中。

## 数据准备

预览命令只读取已有文件。真实评测还需准备以下资源。

- **TeamStateBench** 已包含[时间线和冻结会话](../../scripts/teamstatebench/data/README.md)。
  运行器会按所选任务准备仓库副本、Git 快照和 `products.db` 等资源。详见[工作区准备](../../scripts/teamstatebench/docs/commands.md#prepare-the-selected-workspaces)。
- **CL-Bench** 已包含题目。下方命令从 [Database Exploration 数据集](https://huggingface.co/datasets/continual-learning-bench/database-exploration)
  下载 `products.db` 和 `products_drifted.db`，校验文件摘要，安装 Codex 0.154.0 和 Claude Code 2.1.333，并执行本地自检。只跑 ICLSystem 时可省略 `--with-cli`。

```bash
PYTHON=python3.13 bash scripts/clbench/bootstrap.sh --with-cli
```

## 快速开始

以下命令无需 Docker 或 API 密钥，不产生模型费用。

```bash
scripts/teamstatebench/.venv/bin/tsb paper plan
scripts/teamstatebench/.venv/bin/tsb run --memory mem0 --timelines WH-02 --plan
scripts/clbench/.venv/bin/python scripts/clbench/bench.py plan
```

TeamStateBench 列出 15 组论文配置，并预览一条包含 5 个任务和 13 个检查点的办公时间线。
CL-Bench 展示两个模型和七种执行器与记忆配置组合的 70 轮计划。

### 每种方法检查一题

[统一入口](../../scripts/run_collaborative_eval.sh)默认使用各基准的 `.venv`，也可用 `PYTHON` 指定解释器。
`plan` 和 `run` 对应常规评测的预览和执行。`smoke --plan` 只预览单题检查。
**去掉 `--plan` 会消耗模型额度。** 一题可能包含多次模型请求。

```bash
./scripts/run_collaborative_eval.sh teamstatebench smoke --memory bm25 grep --parallel 2 --task-model qwen3.8-flash --plan
./scripts/run_collaborative_eval.sh clbench smoke --models ds --harnesses icl codex --arms none --workers 2 --plan
```

- **TeamStateBench** 保留 M1–M6，略过 13 段干扰会话后运行 WR-09/T1。两个对照组跳过记忆写入。
  每个预设的结果保存在 `scripts/teamstatebench/outputs/sample-*/<preset>/sample.json`。
  运行前核对各角色的模型。`--task-model` 只改变任务模型，按需另设 `--memory-model` 和 `--embedding-model`。
- **CL-Bench** 为每个有效组合运行第 0 轮首题，每次新建 `scripts/clbench/runs/sample-*/` 批次。
  逐组分数见 `sample.json`。ICLSystem 查看 `state.json`，CLI 查看 `actions.jsonl`。原版预设支持 `ds` 和 `luna`。
  使用 `--arms full` 前先用 `bench.py up` 启动 MemOS。首题没有跨题历史。

Qwen 搭配 MemOS 的步骤见[单题验证](./samples_zh.md)。单题结果与正式评测分开保存。

## 进阶运行

**以下运行会产生模型费用。** 请先完成相应基准的配置和数据准备。

### TeamStateBench

使用 Mem0 预设跑完 36 条时间线。运行器为适配器准备独立环境。
除任务模型外，这个预设还需要 Chat Completions 和 1,536 维向量服务。

```bash
(
  cd scripts/teamstatebench &&
  source .venv/bin/activate &&
  tsb run --memory mem0 --workers 4 --output outputs
)
```

可用 `--timelines WH-02` 限定时间线，或用 `--category team_update` 只统计团队更新检查点。
改变任务范围时使用新的输出目录。中断后在原命令后加 `--resume`，已完成的时间线保留，未完成的时间线从空记忆重新开始。
完整实验见[论文复现流程](../../scripts/teamstatebench/docs/reproduction.md)。

### CL-Bench

完整实验启动本地 MemOS 服务，为两个模型和七种条件安排 2,800 次作答。
三个 Harness 都有无记忆组与 MemOS 组，Claude Code 另有原生记忆组。
命令末尾的参数限制并发轮数，每轮内按题序串行执行。

```bash
bash scripts/clbench/run_all.sh matrix-k5 4
```

中断后请保留原仓库路径、`scripts/clbench/runs/`、`scripts/clbench/state/` 和 PostgreSQL 数据卷。确认旧调度器已停止后，使用以下命令重启服务并完成剩余任务。

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py up
scripts/clbench/.venv/bin/python scripts/clbench/bench.py resume --batch matrix-k5 --workers 4
```

如需使用 Qwen 分别付费验证一道题，请参考 [MemOS 单题验证](./samples_zh.md)。

## 评分与本地输出

- **TeamStateBench** 按计划内任务计算[任务完成率和进度分](../../scripts/teamstatebench/docs/evaluation.md#metrics)。
  所有适用检查项均通过才算完成。先计算每个任务通过的适用检查项占比，再对任务取平均，得到进度分。
  没有适用检查项的任务在两项指标中均记零。
- **CL-Bench** 答对时得分为 15 减去 SQL 查询次数，答错记零。每轮 40 题的总分除以 600 得到该轮 Reward。
  [汇总报告](../../scripts/clbench/METHOD.md)对所选模型和轮次的 Reward 取平均。

| Benchmark | 示例输出目录 | 重点文件 |
|---|---|---|
| TeamStateBench | `scripts/teamstatebench/outputs/mem0/` | `scores.csv` 列出任务数、SR 和 PS，`summary.json` 记录所选任务、各环节模型和用量。 |
| CL-Bench | `scripts/clbench/runs/matrix-k5/report/` | `summary.md` 和 `CLBench.xlsx` 汇总批次结果，`rounds.csv` 和 `questions.csv` 可查看逐轮和逐题明细。 |

CL-Bench 在全部轮次通过校验后生成本批报告。可在仓库根目录查看进度。

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py status --batch matrix-k5
```

全部任务结束后，用以下命令停止本地服务并保留数据库卷。

```bash
scripts/clbench/.venv/bin/python scripts/clbench/bench.py down
```

## 扩展与贡献

- 可参考[示例](../../scripts/teamstatebench/examples/my_memory.py)编写 TeamStateBench 适配器。
  不同时间线之间隔离记忆，`write` 返回前完成索引，用 `--memory` 指定适配器路径。
- 调整 CL-Bench 时保留[题序](../../scripts/clbench/reference/order.json)，并说明跨题反馈、检索或判分发生的变化。可按[复核说明](../../scripts/clbench/VALIDATION.md)检查结果。

请遵循[结果提交规范](../../CONTRIBUTING.md#submitting-benchmark-results)及[第三方声明](../../THIRD_PARTY_NOTICES.md)。原始轨迹、记忆文件和密钥仅保存在本地。
