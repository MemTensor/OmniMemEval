# CL-Bench 评测复核

## 离线检查

在 `scripts/clbench` 下完成[安装和数据准备](README.md)后，运行以下命令。它们不会调用模型。

```bash
.venv/bin/python bench.py plan
.venv/bin/python bench.py selftest
```

- `plan` 列出所选模型、执行器、记忆条件和计划作答次数。
- `selftest` 核对数据库和依赖源码摘要，按 [order.json](reference/order.json) 检查题序与题面，验证数据库切换前后的 SQL 执行、工具反馈配对、文件操作上限和用量统计。报表自检使用合成数据和临时文件。

## 复核本地批次

将下方的 `matrix-k5` 换成本地批次名。保留原始运行目录，使用项目记忆时还需保留 `state/product` 下的服务回执。

```bash
.venv/bin/python bench.py status --batch matrix-k5
.venv/bin/python bench.py report --batch matrix-k5
```

1. 对照 `plan.json` 和 `status` 检查每轮进度。只有全部计划轮次完成后才能生成正式报告。
2. 用 `report/questions.csv` 对照逐题轨迹，检查题号、SQL 查询次数、提交反馈与判分。ICLSystem 的轨迹在 `state.json`，CLI 的轨迹在 `actions.jsonl`。
3. 项目记忆组核对空间归属、写入完成回执和下一题的检索顺序。原生记忆组核对文件快照与下一题的模型输入。
4. 依据[计分规则](METHOD.md)核对 `report/rounds.csv` 和 `report/summary.md`。在 `report/details.csv` 中检查 SQL 超时、用量缺口和估算费用。
