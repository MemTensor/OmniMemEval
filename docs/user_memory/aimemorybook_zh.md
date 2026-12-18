# AI-Memory-Book

[用户记忆](./README_zh.md) · [English](./aimemorybook.md) ·
[环境配置模板](../../env_examples/.env.aimemorybook)

## 本地安装与冒烟测试

在 Linux 上使用独立的 Python 3.12 环境，SQLite 需支持 FTS5。适配器会导入
[固定版本的源码](https://github.com/Afloat16/AI-Memory-Book/tree/405299b978c5a01f7e6eb62ad494e5d9472fb59c)
及其评测模块。准备好 [LongMemEval-S 清洗版数据](../../data/longmemeval/README.md)
后，在 OmniMemEval 仓库根目录执行以下命令。

```bash
python -m pip install -r requirements-dev.txt
git clone https://github.com/Afloat16/AI-Memory-Book.git ../book-omni
git -C ../book-omni checkout --detach 405299b978c5a01f7e6eb62ad494e5d9472fb59c
export BOOK="$(cd ../book-omni && pwd)"
export LC_ALL=C.UTF-8 PYTHONPATH="$BOOK:$BOOK/src:$PWD/scripts"
./scripts/run_lme_eval.sh --lib aimemorybook --env env_examples/.env.aimemorybook \
  --version aimemorybook_smoke --streaming 1 --start-idx 0 --end-idx 0 \
  --wait-after-ingest 0 --to-step 2
```

在 Python 3.12.16 和 SQLite 3.55.0 下，以上离线检查已完成第 0 个对话的初始清理、
逐会话写入、检索和最终清理。此检查不生成答案或分数。每次新评测应使用不同的
版本名，单独复制模板并指定新的私有空目录 `AIMEMORYBOOK_DIR`。数据库和评测
日志可能包含原文。清理操作只删除指定用户的记录。

## 检索与作答模式

SQLite 按写入顺序保存原始轮次。同一用户重复写入相同会话键时，规范化后的内容和
日期必须一致。每次检索为当前用户重新建立本地索引。检索仅使用问题、精确到分钟的
UTC 日期、角色和文本。选出的完整轮次以紧凑 JSON 存储，历史记录不超过 58,000 个
UTF-8 字节。按时间排序后最多保留 `TOPK=2000` 个会话组。字节上限不含作答提示词和
可选的日历提示。LoCoMo 的每段对话只写入一次，保留双方姓名和图片说明，两位
参与者均按用户发言处理，享有相同的检索优先级。

- `AIMEMORYBOOK_READER=0` 使用评测框架的标准作答阶段。全量评测需按
  [用户记忆指南](./README_zh.md) 安装依赖和配置模型，可能产生费用。LoCoMo 始终
  使用标准作答流程。
- `AIMEMORYBOOK_READER=1` 用于独立的
  [LongMemEval 回放程序](https://github.com/Afloat16/AI-Memory-Book/tree/405299b978c5a01f7e6eb62ad494e5d9472fb59c/benchmarks/omni22)，
  通过 `reflect_answer` 传递后端生成的答案。此模式采用不同的作答模型和提示词。
  程序调用上游逐会话写入、检索、作答函数，每段对话使用单独的临时数据库。
  作答模型接收由检索轮次和提问日期生成的日历提示，不接收参考答案、题号或类别。

保留前述环境变量后，可执行以下命令在本地准备全部 500 个提示词。

```bash
export OMNI_DIR="$PWD/results/aimemorybook-queue"
export LME_DATA="$PWD/data/longmemeval/longmemeval_s_cleaned.json"
python "$BOOK/benchmarks/omni22/run_pipeline.py" prepare
```

请妥善保管本地队列。准备阶段会为每题返回临时占位符，不能用来计分或续跑。
将完整匹配的作答和评判记录放入 `$OMNI_DIR/results.json`，再运行
`python "$BOOK/benchmarks/omni22/run_pipeline.py" replay` 重建提示词、核对摘要，
并使用固定版本的评判和统计程序计算分数。独立的付费程序使用同目录中的证书加密输出。
自行复跑时需使用自己的证书及配套私钥，以便解密结果。本地适配器本身无需密钥。

## 结果来源

Afloat16 于 2026 年 12 月 18 日使用[适配器固定版本](https://github.com/Afloat16/OmniMemEval/tree/5b63b06416232e50b93c07e34193681d1ea90945)完成 LongMemEval-S 全量评测。[复现说明和逐题记录](https://github.com/Afloat16/AI-Memory-Book/tree/4e058d4eabf25b4cc7c4ae392ac2087ed998c4b1/benchmarks/reports/round22-20261218/omni)包含数据版本、依赖、命令、用量和离线复核脚本。

本次按会话写入，使用本地原生 CPU 后端、top-k 2000 和上述直接回答模式。答题模型为 OpenAI gpt-6.2-sol，推理强度为 high，输入包含完整选中轮次、日期提示和自定义指令。全部 500 次答题的输入共 6,690,623 个 token。判分沿用本仓库默认提示词和 gpt-4o-mini-2024-07-18，每题一次，温度为零。无剔除、重试或择优重跑。公开数据参与过检索开发，答题模型、提示词和证据预算与推荐配置有差异。原版 LongMemEval 提示词的复评结果未纳入本表。
