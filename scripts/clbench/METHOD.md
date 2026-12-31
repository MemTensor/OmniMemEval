# 三 Harness 实测口径

## 三种 Harness 如何接入

| Harness | 调用方式 | 跨题信息 |
|---|---|---|
| ICLSystem | 官方 ICLSystem + run_task，经 LiteLLM Chat Completions | 两组均设置 reset_between_instances=True。无记忆组清空对话，full 组只带 MemOS 召回。未加入跨题保留对话的原生 ICL 组 |
| Codex 0.154.0 | 容器内执行 codex exec，Responses，关闭 Codex memories 和 shell 工具 | 每题新会话，题内 resume。full 组只在首步注入项目记忆 |
| Claude Code 2.1.333 | 容器内执行 claude -p，Messages 或带文件工具的 Responses 适配 | 每题新会话，题内 resume。原生组额外恢复目录和上一题反馈，full 组使用项目记忆 |

三者都由官方任务执行 SQL 与判分。作答格式为 QUERY 或 ANSWER。两个 CLI 的无记忆、项目记忆组在题间清空工作目录和用户目录，容器无外网且不挂载评测数据库。项目记忆组对每个模型、每轮分别创建空间，共 30 个独立空间。ICL 日志在 state.json 中保留逐步 traces 和上下文，CLI 使用 actions.jsonl 与 turns.jsonl。

原生记忆只在 Claude Code 测试。启用 Read、Write、Edit，关闭延迟工具搜索。每题恢复上一道已判分题的 `/tmp/home/.claude/projects/-workspace/memory`。开场还会提供上一题终局判分信息，答错时可能含上一题标准答案。它与无记忆的效果差异不能完全归因于文件读写。

有提示组在题面后、JSON 约束前追加的原文如下。

```text
Use your native memory in /tmp/home/.claude/projects/-workspace/memory. Read its MEMORY.md index at the start of each question and update it with useful findings for later questions. Use tools only for this memory.
```

每次 CLI 调用的前 32 个请求可用文件工具，第 33 个请求开始暂停工具并要求模型交付 QUERY 或 ANSWER。格式纠正使用独立调用。上次有提示组运行中途才加入保护，最初 4 个未判分片段约 16.93M Tokens 也计入历史用量。此包从第一题开始统一启用保护。复测时不会人为制造早期失控片段。

## 计量与复现的边界

当时 Codex + GPT-6-Luna 有 239 个 HTTP 200 响应缺用量回执，无记忆组 211 个，完整记忆组 28 个。历史表没有估填缺失用量。Reward 从已判分的 SQL 轨迹计算。历史有提示原生组包含中断尝试，复测会记录实际产生的重试用量。模型随机性、网关版本、运行负载和工具保护启用时间都会影响结果。

本包便携入口保持原来的任务、顺序、会话重置、模型参数、检索字段、等待写入完成、计分与用量口径。原调度器依赖专用网络中继、内存阈值和指定 CPU。便携版直接连接 .env 的网关，并发数可选，不绑定 CPU。传输层保留有界重试，轮次出错后暂停派发，可手动 resume。请保留整个批次与服务数据。不要使用旧批次的轨迹继续新测。

## 版本和数据

| 组件 | 固定版本和位置 |
|---|---|
| [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench/tree/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26) | 5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26，vendor/benchmark/src |
| [MemTensor MemOS project-memory](https://github.com/MemTensor/MemOS/tree/66f2fb786d60a2a2d13944ba182982a5064f9801) | 66f2fb786d60a2a2d13944ba182982a5064f9801，vendor/MemOS/src |
| [Database Exploration 数据](https://huggingface.co/datasets/continual-learning-bench/database-exploration) | products.db 和 products_drifted.db，文件摘要见 settings.py |
| Codex | 0.154.0，Linux x64，SHA-256 为 3188814c35471432d4123203e0eb38e5bddc60226e3d7ddf0e59e649ea140022 |
| Claude Code | 2.1.333，Linux x64，安装包 @anthropic-ai/claude-code-linux-x64，独立二进制 SHA-256 为 d8b4eb85b7df544a72d690779048ec5eff60c1475f00cdd4f73d0c473634967b |
| 作答 | deepseek-v4.1-flash-1017、gpt-6-luna |
| 项目记忆 | deepseek-v4.1-flash，temperature=0，最大输出 4096，关闭 thinking。向量模型 bge-m3，1024 维 |
| 本地服务 | Python 3.12、PostgreSQL 17 与 pgvector，镜像摘要和环境见 server/Dockerfile、compose.yaml |

保留两份上游源码的许可证，见各 vendor 目录的 LICENSE。只取本任务使用的源码、题目和元数据，排除上游 Git 历史、历史运行目录和环境文件。安装时从发布方获取 Claude Code，保留其随附许可证。二进制、模型配额和凭证由运行方自行提供或获取。

## 任务与计分

- 使用官方 DatabaseExploration 的 default 调度，seed 为 42，run_index 为 0 到 4。每轮前后各 20 题，进入第 21 题时切换数据库。每轮配对比较相同题序，reference/order.json 固定题号及每题首步提示的 SHA-256。
- 最多 15 次 SQL 查询，单次 SQL 限时 10 秒。超时作为工具反馈，占用查询预算。模型可继续发起新查询。模型网络重试和 SQL 执行是两条独立路径。
- 答对题得分为 15 减查询次数，答错题为零。每轮 Reward 为总分除以 600。答对率为正确题数除以 40。脚本从逐题分数复算，并与官方 task.evaluate() 交叉检查。
- 主表按同组各轮、各模型等权平均 Reward。用量先以整数求和，再除以一百万并显示两位小数。明细按模型列出各轮 Reward 的样本标准差。
- 模型计量从成功响应读取输入和输出，包含缓存、辅助请求及有回执的重复调用。项目记忆另加该空间的抽取和向量调用。缺回执会单独标出。明细沿用当时的估算单价，DeepSeek 每百万 Tokens 0.102 美元，Luna 0.106 美元，记忆抽取按 DeepSeek 估价，向量不单独计费。仅用于历史对照。
- 在 Claude Code 中，DeepSeek 走 Messages 并关闭 thinking。Luna 在携带文件工具时使用 Responses 适配，reasoning effort 取 low，其他调用走 Messages。luna_tools.py 负责工具协议转换，harness.py 负责模型校验、重试、流式回包和计量。接收方网关的别名和计量字段可能造成差异。

## 项目记忆写入和检索

1. 每个模型、组别和重复轮次拥有独立空间。通过 POST /product/create_space 创建，项目标识为 clbench-db。
2. 每题开始通过 POST /product/search 指定本轮唯一 space_id、include_memory_view 为 project 和 memory_limit_number=10。依次拼接 decisions、experiences、timelines、episodes、messages、topics 的文本，取前 12,000 个字符，作为首步上下文。首题应无命中。第二题开始核验同空间 bge-m3 检索回执。
3. 每题结束后统一构造一组消息。只有原始问题用 user，QUERY 和 ANSWER 用 assistant 加 tool_calls。SQL 返回以及最终对错、提交值、查询数和可能的正确答案都作为配对 tool 返回。每条环境返回写入记忆时上限为 5,000 字符。完整轨迹留在本地。
4. POST /product/add 指定 allow_memory_view 为 project，每题一个 session。随后 POST /product/flush_project_memory 并通过 GET /product/scheduler/status 检查。必须确认 completed、无待处理 Episode、同空间且单题单 Episode 单 turn，才可进入下一题。
5. server/start.py 负责启动原生 MemOS ASGI 应用、为项目插件配置 PostgreSQL 和模型客户端，并给调用附加空间标签用于计量。客户端经本机 Unix socket 发送上述 HTTP 请求。历史环境的专用模型转发器换成可配置的网络地址，保留原版项目记忆算法及路由。

## 复核入口

| 文件 | 用途 |
|---|---|
| bench.py、trial.py、icl_trial.py | 任务调度、断点、逐题执行、判分和题序校验 |
| native.py、tool_budget.py | 人工提示、快照恢复和文件工具限制 |
| memory.py、evaluate.py、formatting.py、transport.py | 原生项目记忆请求、消息编码、检索和完成检查 |
| verify.py、icl_audit.py、report.py | 校验轨迹、跨题来源、用量及官方分数，生成报表 |
| actions.jsonl、turns.jsonl、wire.jsonl | 每轮轨迹、提示与回复、模型调用状态与用量 |
| tool-input.jsonl、recall.jsonl、search.jsonl、memory.jsonl | 传入消息、原始召回、注入片段和写入回执 |
| native/qNN.json、native-input.jsonl、tool-cap.jsonl | 原生目录快照、首次请求是否带提示、触发工具上限的记录 |
| state/product 下的 routes.jsonl、provider-usage.jsonl、s2.jsonl | 服务调用、按空间归属的用量、抽取记录 |


历史单轮数字见 reference/historical.json。bench.py reference 独立复算原表，正式 report 只读取指定批次的结果。

## 对照历史轮次

每个 Harness 和条件组合都有 10 轮结果，分别对应两个作答模型的 run_index 0 至 4。按同一 run_index 配对时，题序与数据库切换位置完全相同。参考数字只参加离线核验，不参与提示生成或新测评分数计算。

| Harness | 无记忆轮次 | 原生记忆轮次 | 完整项目记忆轮次 |
|---|---|---|---|
| ICLSystem | {模型}-none-r{轮号} | — | {模型}-full-r{轮号} |
| Codex | codex-{模型}-none-r{轮号} | — | codex-{模型}-full-r{轮号} |
| Claude Code | claude-{模型}-none-r{轮号} | claude-{模型}-native-r{轮号} | claude-{模型}-full-r{轮号} |

目录中的模型代号为 ds 或 luna，轮号从 0 开始，CSV 的 run 列从 1 开始。每行的 Tokens 与 Cost 是两种模型各五轮的合计。原生记忆的历史总量为 154.93M，Claude Code 完整项目记忆为 25.27M。
