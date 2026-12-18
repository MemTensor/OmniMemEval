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

- `AIMEMORYBOOK_READER=0` 使用评测框架的标准作答阶段。调用托管模型时需按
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

### PersonaMem v2

Afloat16 于 2026 年 12 月 18 日使用[固定版本地作答模型](https://github.com/Afloat16/AI-Memory-Book/tree/aab01d3872b17846aa3c694990cbdfb41cfdf56e/benchmarks/omni22/pm)
和[同一适配器](https://github.com/Afloat16/OmniMemEval/tree/5b63b06416232e50b93c07e34193681d1ea90945)
完成评测。[复现材料](https://github.com/Afloat16/AI-Memory-Book/tree/7b4a4080ef51c2b215d06cec12cf61187328c2f1/benchmarks/reports/round22-20261218/pm/)提供 `METHODS.md` 中的完整命令、数据校验值、
训练记录、逐题选项与判定，以及独立复核程序。全程无需调用托管 API。

程序为 200 名用户分别写入[32K 文本对话](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba)，
每 20 条消息分为一组，排除系统消息和空白发言。本地原生 CPU 检索仅接收问题，
使用 top-k 2000 和 58,000 字节历史上限。此评测应取消设置 `AIMEMORYBOOK_DIALOGUE`。
在 `AIMEMORYBOOK_READER=0` 下，
上游标准作答阶段将原始提示词发送给本地客户端。只有作答阶段能看到打乱后的四个选项。
逻辑回归分类器根据选项用词、与问题的重合度评分，再结合检索到的用户原话和明确的
遗忘请求调整分值。该方法可能漏掉间接撤回，训练选项的措辞规律也可能影响成绩。

训练集与评测集有一名用户的 ID 和 32K 历史路径相同。拟合前剔除了该用户的全部 20 条
训练记录，另排除与开发样本重合的 1,758 条训练记录和其余 10 条无效训练记录。
最终训练覆盖 721 人的 16,761 题。开发阶段另以 78 名验证用户的 225 题比较候选方法。
全部评测题的提示词哈希固定后，每题仅作答一次。上游按选项匹配计分，5,000 题中
答对 2,718 题，无跳过、失败、超时或剔除。该监督学习模型与推荐的托管作答模型不同。

## 共享对话检索

仅评估 LoCoMo 时，可使用[固定对话版本](https://github.com/Afloat16/AI-Memory-Book/tree/d4d5d26da7850c4bb05d7cb0801b7400dda090cb/benchmarks/omni_locomo)，设置 `AIMEMORYBOOK_DIALOGUE=1` 和 `AIMEMORYBOOK_READER=0`。
首次选取 20,000 字节的原始发言，再用最多 25,000 字节补全相邻对话和跨会话重复提及的内容。两位说话者的优先级相同。检索仅使用问题文本，top-k 为 2000。其他任务请取消这个选项。

Afloat16 于 2026 年 12 月 18 日完成 LoCoMo 四个非对抗类别的全部评测。[逐题记录](https://github.com/Afloat16/AI-Memory-Book/tree/90f656d3a1294e987c294eb4c99202b3f686c691/benchmarks/reports/round22-20261218/locomo/)提供数据署名、复现命令、配置与算术复核方法。
通过 Responses 使用 gpt-6.1-terra 高推理模式，沿用上游答题消息，使用 gpt-4o-mini-2024-07-18 和默认判分提示词，一轮答对 1,399/1,540 题。重复问题保留，无失败或跳过。1,540 次回答的输入共 16,834,254 个 token。公开集的证据覆盖测试用于调整检索预算，未跨轮择优。

## BEAM 检索

仅在 BEAM 100K 的[配对版本](https://github.com/Afloat16/AI-Memory-Book/tree/2280a46bff680ba4fab9ff72e0de2c82dcff2d09/benchmarks/omni_beam)启用 `AIMEMORYBOOK_PAIRED=1`，同时使用 `AIMEMORYBOOK_DIALOGUE=0` 和 `AIMEMORYBOOK_READER=0`。配对检索按 58,000 字节预算保留带日期的原始对话轮次。其他任务请关闭 AIMEMORYBOOK_PAIRED。

2026 年 12 月 18 日，Afloat16 运行了全部 400 道 BEAM 100K 问题。
[逐题记录、复现命令和来源](https://github.com/Afloat16/AI-Memory-Book/tree/e26a8be0d6fb45a8e90568f9321beceecc25f4bd/benchmarks/reports/round22-20261218/beam100k/)包含一次完整作答与评判。
使用原始作答提示，通过 Responses 调用 gpt-6.1-terra high，再由温度为零的
gpt-4o-mini-2024-07-18 评判 838 项细则和 40 道排序题。没有失败或替换。
平均分 75.90，总体标准差 30.55。输入量包含指令，配对策略参考了公开集证据覆盖率。

### BEAM 10M

仅在 BEAM 10M 专用程序中设置 `AIMEMORYBOOK_TEN=1`，其余可选模式均关闭。
同一用户的存储快照不变时，重复查询可复用本地索引。调用上游写入函数之前，
先按原始顺序展开每个会话，在非空时间锚点变化时分段。开头没有日期的轮次
与首个有日期的片段归为一段，避免把多天的内容都标成首日。921 段包含全部
208,696 条消息，每题最多返回 200 个片段，合计不超过 38,000 个 UTF-8 字节。
安装、队列验证和回放步骤见产品的 [BEAM 10M pipeline](https://github.com/Afloat16/AI-Memory-Book/blob/030b800fc940b5c60a3f6763d8e01bc98f850f79/benchmarks/omni_beam10/PIPELINE.md)。

2026 年 12 月 18 日，Afloat16 使用原始 BEAM 提示和 gpt-6-luna high 完成 200 题。
有两次请求未返回正文。[完整记录](https://github.com/Afloat16/AI-Memory-Book/tree/7c9e20702c1a9fa01ab5e7945decf8b162b069c1/benchmarks/reports/round22-20261218/beam10m/)说明了如何保留原有的 18 份回答，
增加剩余 182 题的输出上限并统一评判一次。gpt-4o-mini-2024-07-18 裁判共调用 419 次，
无解析失败。平均分 60.31，总体标准差 38.25，平均输入量包括指令。

### HaluMem-Medium

Afloat16 使用[固定评测程序](https://github.com/Afloat16/AI-Memory-Book/tree/d225f7adeeb098b22957bdb431046943eae22c82/benchmarks/omni_halu)
准备了 20 名用户的全部 3,467 题。[复现材料](https://github.com/Afloat16/AI-Memory-Book/tree/31c7cd97205300f1225cd57742fa5a4bfabeeddc/benchmarks/reports/round22-20261218/halumem/)包含哈希、
回放命令、模型设置和覆盖范围。启用 `AIMEMORYBOOK_HALU=1`，同时关闭直接作答、
配对、双人对话和 BEAM 10M 模式。仅在用户和历史快照均未变化时复用原生索引。
每组证据以日期开头，保留原始角色和正文。历史上限为 14,600 个 UTF-8 字节，
含行分隔符，不含作答提示词，最多返回 200 个会话组。

首名用户的公开历史曾用于免费检索对比。完整队列逐条保留 278 次重复出现的输入。
作答采用原始提示词和 gpt-6-luna，推理强度为 medium，模型与推荐配置不同。
判分采用本仓库标准提示词和 gpt-4o-mini-2024-07-18，温度为零。此表仅衡量问答准确率，
原版 HaluMem 还考察记忆提取和更新。

Afloat16 于 2026 年 12 月 18 日完成全部 3,467 题，上游问答评分判对 2,840 题（81.92%）。
共调用 6,934 次，每个序号独立作答和评判各一次，没有失败或排除记录。上下文均值包含完整输入。
