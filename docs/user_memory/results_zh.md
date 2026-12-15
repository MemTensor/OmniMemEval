# User Memory Evaluation（用户记忆评测）结果

[English / 结果总览](./results.md) · [文档索引](../README_zh.md) ·
[运行指南](./README_zh.md)

本文提供中文阅读说明与结果表入口。汇总分数维护在
[英文结果总览](./results.md)，分类成绩和公开参考结果按 benchmark 分页维护，
避免中英文表格更新不同步。

## 评测设置与可比性

结果分为两类：

- **统一流程复现结果（Reproduced Results）**：配置明确，完整评测流程能够通过
  本仓库的 adapter 和 benchmark 代码运行，并有产物支持成绩核验。
  可以由贡献者运行；模型、数据范围、提示词、部署和其他配置差异需要明确披露。
- **公开参考结果（Published Reference Results）**：来自外部报告，完整评测流程
  目前尚不能通过本仓库的 adapter 和评测代码复现。

能否通过本仓库代码复现决定结果分类，配置是否一致影响可比程度。
英文评测设置中的写入、答案和评分模型是推荐的共同配置；使用其他模型不会
自动使成绩变为公开参考结果。额外使用推荐写入模型开展对照评测是自愿的，
不是进入复现区的前提。即使同属复现区，也应结合各行披露的配置进行比较。
对于托管服务，内部模型已知时应记录，未知时注明未披露，不默认其符合推荐配置。

模型标识、后端部署说明和指标定义见
[评测设置](./results.md#evaluation-setup)，各后端的整体分数见
[结果汇总](./results.md#result-summary)。横线 `-` 表示当前快照未收录可比的完整复现结果，
不表示零分。

## 指标与结果入口

| Benchmark | 主要指标 | 结果与范围说明 |
|---|---|---|
| LoCoMo | LLM 评分准确率 | [非对抗性问题子集与分类结果](./benchmark_results/locomo.md) |
| LongMemEval | LLM 评分准确率 | [LongMemEval-S 与按题数加权的总体分数](./benchmark_results/longmemeval.md) |
| BEAM | Nugget 分数 | [100K / 10M 的结果、范围与评分定义](./benchmark_results/beam.md) |
| PersonaMem v2 | 选项匹配准确率 | [偏好类型与多次运行汇总](./benchmark_results/personamem-v2.md) |
| HaluMem | LLM 评分准确率 | [问题类型与分类结果](./benchmark_results/halumem.md) |

`Context Tokens` 是每道问题发送给答案模型的平均输入 token 数，
包含答案提示词和检索上下文，不是单纯的后端返回文本长度。
在准确率可比时，较低数值表示较高的 token 效率。
具体定义见英文结果总览，各 benchmark 的范围和汇总方式以对应详细结果页为准。

## 复现与提交结果

运行准备和命令见[运行指南](./README_zh.md)，
快照复现说明见[Reproduction Notes](./results.md#reproduction-notes)。

提交结果时，请附上运行作者、版本、数据范围、配置、指标汇总方式、
失败/跳过情况，以及可重算分数的公开逐题产物。
适配器接入并不自动证明其分数可收录。
完整要求见[结果提交规范（英文）](../../CONTRIBUTING.md#submitting-benchmark-results)。
