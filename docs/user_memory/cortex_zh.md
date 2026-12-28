# Cortex CLI

[用户记忆评测](./README_zh.md) · [English](./cortex.md) · [环境变量模板](../../env_examples/.env.cortex)

## 运行要求

请先按照[用户记忆评测指南](./README_zh.md)安装依赖，并准备所需数据集。
在运行 Python 的机器上使用本机版 Cortex 0.9.3 CLI。测试使用的开发版本为
`55393148`。CLI 必须报告 `cortex 0.9.3` 并支持
`object context-pack --session-rank --transcript-jsonl`。
0.9.0 版没有此命令。适配器不会自动安装 Cortex。

```bash
cp env_examples/.env.cortex .env.cortex-smoke
chmod 600 .env.cortex-smoke
```

将 `CORTEX_CLI` 设为可执行文件的绝对路径。将 `CORTEX_SCRATCH_DIR`
设为私有可写目录下的空目录或尚不存在的目录，使用无符号链接的本机绝对路径。
在 WSL 中使用 Linux 可执行文件和 Linux 文件系统。
每个数据集的每次运行都要使用独立的临时目录和新的 `--version`。
续跑时保持二者配对。旧检查点与空数据库混用可能导致跳过写入。
同一用户只能有一个写入进程。

临时目录以**明文**保存评测对话。仅使用公开评测数据，切勿指向现有的
Cortex 数据目录。适配器使用独立配置，为各个评测用户创建独立存储。
写入和检索无需服务器、模型端点或凭据。清理会删除目标评测用户的全部临时数据。
流式模式会在保存检索检查点后清理该用户的数据。

## 仅运行检索

以下命令在 LongMemEval-S 上测试两个样本（包含首尾索引）的写入、检索和清理。
此冒烟测试已在 Linux、Python 3.12 和上述原生开发版本上通过。

```bash
bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-smoke \
  --version cortex_smoke --streaming 1 --start-idx 0 --end-idx 1 --top-k 20 --to-step 2
```

全量检索时将模板分别复制为 `.env.cortex-lme` 和 `.env.cortex-locomo`，
填写可执行文件路径，并为两个数据集分别指定**不同的新目录**。

```bash
bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-lme \
  --version native_s2 --workers 3 --top-k 20 --num-runs 1 --to-step 2
bash scripts/run_locomo_eval.sh --lib cortex --env .env.cortex-locomo \
  --version native_l2 --workers 2 --top-k 20 --num-runs 1 --to-step 2
```

继续前检查各自 `*_search_status.json` 的计数和失败记录。
以上命令会在调用模型之前停止。如需生成回答和评分，请在私有配置文件中填写回答及
评分模型的端点和密钥，然后用对应的全量命令将 `--to-step 2` 替换为
`--from-step 3`。这会向提供商发送评测内容，可能产生费用。
请勿将凭据文件或未经脱敏的输出提交到 Git。

## 传给回答模型的内容

适配器为每条消息保存时间、角色和文本。JSON 中的 U+FEFF 会进行转义，解码后还原原文。序列化后单行超过 36,000 个字符或
64 KiB 时会按顺序切分，保留角色和时间。CLI 按会话进行词法排序，
不使用嵌入、压缩或直接生成回答。`CORTEX_MAX_CHARS` 的取值为 1 至 36,000，
默认值为 36,000，限制原生证据包的字符数。适配器将引用与已保存的字节逐一核对，
按排名选取最多 `TOPK` 条片段（默认 20 条），再按证据包中的顺序呈现。

LoCoMo 在同一份对话中保存双方发言及数据集提供的图片说明。
标准回答阶段会合并内容相同的两段发言人上下文。请单独统计实际回答提示词的
token 数。历史 Cortex 实验使用语义检索和不同的模型，其分数不能代表此适配器。

## 结果来源

[Algol 的运行记录、设置和验证脚本](./cortex_runs/README.md)覆盖清洗后的
LongMemEval-S 和 LoCoMo 第 1 至 4 类问题。两个公开题集均用于开发。
结果见[跨基准汇总](./results.md#result-summary)。评测在本地运行 0.9.3 CLI，
使用推荐的 OpenAI 日期版本回答模型、评分模型和仓库标准提示词。
记忆后端不调用生成模型。0.9.3 版可执行文件尚未[公开发布](https://github.com/0ryant/cortex-releases/releases)。目前可离线核验记录，完整复现需使用此版本。

独立复现时请先运行上文两条全量检索命令。在两个私有配置文件中设置
`ANSWER_API_KEY` 和 `EVAL_API_KEY`，沿用模板中的模型标识和提供商端点。
设置 `LLM_MAX_RETRIES=3`、`LLM_TIMEOUT_SECONDS=180`。
以下步骤会向所选提供商发送问题、上下文及评分数据，并产生费用。请先设置预算。
请勿将保存的提示词和回答提交至 Git。

```bash
for step in 3 4 5; do
  stop=(--to-step "$step")
  if [[ "$step" == 5 ]]; then stop=(); fi
  bash scripts/run_lme_eval.sh --lib cortex --env .env.cortex-lme \
    --version native_s2 --workers 3 --top-k 20 --num-runs 1 \
    --llm-workers 6 --save-model-input 1 --from-step "$step" "${stop[@]}" || break
  bash scripts/run_locomo_eval.sh --lib cortex --env .env.cortex-locomo \
    --version native_l2 --workers 2 --top-k 20 --num-runs 1 \
    --llm-workers 6 --save-model-input 1 --from-step "$step" "${stop[@]}" || break
done
```

原始运行使用本地网关统计用量并限制总费用。此示例直接连接配置的端点，
**不会强制执行预算上限**。复现时可更改凭据、本地路径和传输端点。
各阶段应保持检索结果和 `--version` 一致。禁用全部失败跳过选项。
报告分数前请逐阶段检查两个数据集的状态和覆盖范围。
