# 2026-12-30 实测源码快照

此目录提供评测脚本与 revision.txt 供审查。report.py 已移除特定批次的实测描述，保留按输入生成报表的逻辑。source_sha256.json 记录所附文件的摘要。上级目录为整理后的可执行版本，请从上级目录运行 bootstrap.sh 和 bench.py。

| 原始文件 | 用途 |
|---|---|
| config.py、driver.py | 生成三种 Harness 的 70 轮任务及派发顺序，原始并发上限 16 |
| trial.py、src/harness.py、src/forward.py、src/luna_tools.py、src/evaluate.py | Codex 和 Claude Code 的 CLI 执行、代理、协议和动作解析 |
| icl_trial.py、icl_formatting.py、icl_memory.py | 官方 ICLSystem、run_task、消息格式和记忆读写 |
| native.py、tool_budget.py、src/native_audit.py | 有提示原生记忆、文件快照和工具请求上限 |
| memory.py、transport.py、formatting.py、server/start.py | MemOS 原生项目记忆服务、检索、写入、处理完成检查 |
| verify.py、icl_audit.py、gather.py、stats.py、usage_check.py、book.py、report.py | 轨迹交叉核对、用量统计和原始报表生成 |

原始脚本会引用旧主机的历史题序、服务目录、模型转发、工作区和 CPU 编号，保留作审查用途。不要从本目录直接执行。src/harness.py 是当时共用的适配文件，包含未被本批次调度的旧分支。具体执行范围以 config.py 的 jobs 为准。

原机专用的 server/provider.py、compose.yaml、monitor.py 只记录源文件摘要。可移植包用上级目录的 provider、Compose 和 bench.py 替代。模型凭证读取脚本、私有转发器和数据库状态未复制。测评用的两个上游源码版本见上级目录 vendor。
