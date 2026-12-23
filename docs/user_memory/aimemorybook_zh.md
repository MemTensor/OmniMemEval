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

#### 2026 年 12 月 23 日 · 监督式选项排序

Afloat16 使用与 12 月 18 日相同的 [32K 文本数据](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba)
和 [OmniMemEval f3d8d35](https://github.com/MemTensor/OmniMemEval/tree/f3d8d35cfce8aead40e028eaea243f0fc25a162a)
完成 200 名用户的 5,000 道题。[逐题记录与结果](https://github.com/Afloat16/AI-Memory-Book/tree/d6b1d65f7d1f286e6d4f279c3dd358f855f609d3/benchmarks/reports/round24-20261223/pm)
和[复现说明](https://github.com/Afloat16/AI-Memory-Book/tree/d6b1d65f7d1f286e6d4f279c3dd358f855f609d3/benchmarks/reports/round24-20261223/pm/METHODS.md)提供离线校验程序、依赖版本、配置和两种输入准备方式。

本地 CPU 检索为每名用户单独建立索引，按 20 条消息分块，仅用问题搜索，top-k 为 2000，历史上限为 58,000 字节。
加速准备流程复用索引，省去适配器重复写入。所有 5,000 份最终提示的哈希均与上次适配器运行逐题一致，包含打乱顺序后的选项。
另一次适配器准备过程在答题前中断，其输出已弃用。原版作答和评分程序按题等权匹配选项，答对 **4,153/5,000（83.06%）**。
每题预测一次，无失败、重试、跳过或排除项，未使用托管模型或裁判。

[固定的作答模型](https://github.com/Afloat16/AI-Memory-Book/tree/11ecb8ce913095604df4447dd36bbc377e737737/benchmarks/round24)
先按对话历史分组做四折交叉预测，再用 LambdaRank 结合逻辑回归分数、选项措辞、与问题的重合度及检索到的用户陈述排序。
剔除与评测用户重叠的 20 条、与开发用户重叠的 1,758 条和 10 条无效训练样本后，使用 721 人的 16,761 道训练题。
在独立的 78 名验证用户、225 道题上，带历史答对 188 题，去掉历史答对 181 题。

正式计分后，固定同一模型，另做全量去历史对照，答对 **4,061/5,000（81.22%）**。
加入历史后，205 题由错变对，113 题由对变错，净增 1.84 个百分点。相对旧版 54.36% 的大幅提升主要来自监督式作答模型。
此前开发用过公开评测集，与零样本作答模型直接比较时需考虑这些差异。

#### 2026 年 12 月 18 日 · 旧版作答模型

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

Afloat16 于 2026 年 12 月 18 日在公开开发集上测了四种更新后的检索方式。
[上一版记录](https://github.com/Afloat16/OmniMemEval/blob/b8385a72132317c63a0a51c0b8c59fb0bfa6805c/docs/user_memory/aimemorybook_zh.md#共享对话检索)用于分析失分，本次更新 LoCoMo、BEAM 10M 和 HaluMem 三项完整成绩，BEAM 100K 保留此前完整成绩。
这四种模式的评测未包含 LongMemEval-S 和 PersonaMem v2。两者的独立评测见上文。

四种模式可以从[统一检索版本](https://github.com/Afloat16/AI-Memory-Book/tree/fe403d194fc95a45bc31733a8428855133f7bdc8)加载，在 PYTHONPATH 中加入仓库根目录及其 src 目录。
每项报告提供对应代码版本、数据来源、命令、题目覆盖、摘要和逐题复算脚本。
每次使用空存储，设置 `AIMEMORYBOOK_READER=0`，只开启当前数据集的一个开关。

三项已完成的更新在读题阶段保留上游消息，通过 Responses API 单独提供各任务的指令文件，使用高推理强度。
全部答案固定后再以原始评判提示调用 gpt-4o-mini-2024-07-18，温度为零。
重复输入按原位置保留，每题作答一次，每个评判项只保留一次有效判定。
输入均值包含指令和全部上下文。不同模型、提示和预算会影响比较。

[LoCoMo](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo) 开启 `AIMEMORYBOOK_DIALOGUE=1`，top-k 设为 2000。
在 45,000 字节内保留发言人、完整对话和图注，补入相关问答与其他会话中的佐证。
gpt-6.2-sol 在四类非对抗题中答对 1,419/1,540（92.14%），每题平均输入 11,060 个 token。
早期 gpt-6.1-terra 版本答对 1,399 题。

## BEAM 检索

[BEAM 100K](https://github.com/Afloat16/AI-Memory-Book/tree/445a7f0ea13d4648b69684acfe0a73ab688d1f43/benchmarks/reports/round22-20261218/beam100k)
仍报告此前的完整版本。开启 `AIMEMORYBOOK_PAIRED=1`，top-k 设为 200，预算为 58,000 字节。
使用原始作答提示、gpt-6.1-terra 高推理强度和标准评判，400 题、878 项判定，均分 75.90，
总体标准差 30.55，平均输入 13,353 个 token。

[另一次开发评测](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/beam100k) 开启 `AIMEMORYBOOK_ARCHIVE=1`，
使用 gpt-6.2-sol 和 70,000 字节历史。保留全部 377 份已生成答案，只补余下的 23 份。
判分时遭遇限流，所链接的记录中有 374 题判分完整，另 26 题尚未评完。该记录不计入表格。

### BEAM 10M

[BEAM 10M](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/beam10m) 开启 `AIMEMORYBOOK_TEN=1`，top-k 设为 200。
会话内非空时间锚点变化时分组，开头无日期的发言归入首组，保留全部 208,696 条消息和 921 组记录。
仅对同一用户且内容未变的存档复用索引。在 104,000 字节内补入低频词的前后提及和附近更新。
gpt-6.2-sol 本轮作答 200 题，判分 419 次，均分 68.29，总体标准差 36.22，平均输入 26,540 个 token。
此前使用 38,000 字节历史的 gpt-6-luna 版本为 60.31。

### HaluMem-Medium

[HaluMem-Medium](https://github.com/Afloat16/AI-Memory-Book/tree/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/halumem) 开启 `AIMEMORYBOOK_HALU=1`，top-k 设为 200。
先选 14,600 字节完整发言，追踪后续修正与变化，总计至多 24,600 字节。
仅评估问答，不包含原始任务的记忆抽取和更新分数。
覆盖 20 名用户，保留 278 个重复输入位置。
gpt-6.1-terra 答对 2,904/3,467（83.76%），平均输入 5,603 个 token。
此前 gpt-6-luna 版本为 81.92%。
