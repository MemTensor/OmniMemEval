# Collaborative Memory Evaluation（协作记忆评测）结果

[English / 完整结果表](./results.md) · [文档索引](../README_zh.md) · [运行指南](./README_zh.md)

数值表统一维护在[英文结果页](./results.md)。本页说明 [TeamStateBench](#teamstatebench) 和 [CL-Bench](#cl-bench) 的指标、对照条件和复核范围。

## TeamStateBench

《TeamStateBench 测评结果》收录了 v15 论文的
[15 组配置](./results.md#paper-results)和
[MemOS Project Memory 补测](./results.md#supplemental-memos-run)。
补测使用 MemOS `f04a0044` 的 `/product` 接口，任务模型为
`deepseek-v4.1-flash-1017`，与论文配置分开列示。

### 指标和任务范围

每条时间线按顺序回放团队历史。Codex 在独立工作区交付任务，程序根据适用的检查点判定交付是否符合协作要求。代码功能测试另行统计。
数据库交接任务允许执行最多 15 次 SQL 查询，达到交接要求则需在 6 次以内答对。

- **任务完成率（SR）** 等于完成任务数除以全部计划任务数。至少有一个检查点适用且所有适用项均通过，任务才算完成。
- **任务进度分（PS）** 先算每题通过的适用检查点比例，再对任务等权平均。三个适用项通过两个时，该题 SR 记 0，PS 记 2/3。无适用项时两项都记 0。

[分类与总体口径](./results.md#metrics-and-coverage)按检查点类型区分团队交接、团队召回、团队更新和个人干扰。
同一题可出现在多类中，总体按时间线和任务合并所有检查点，每题只计一次。
报告提供的通过数可用于复核总体 SR，重算总体 PS 还需要原始逐题判定记录。

### 附表

- [跨用户任务](./results.md#cross-user-tasks)的请求者没有参与该时间线的源会话。联合通过还要求该题涉及的每一类都有适用检查点。
- [历史长度和用量](./results.md#history-and-token-usage)只比较选定时间线的首道判分题。累计输入包含缓存部分，排除建索引用量。部分调用缺少用量记录，相关数值仅为下限。

## CL-Bench

《CL-bench 测评结果》记录了 2026-12-30 的 Database Exploration 实验。
每个条件用两个模型各跑五轮，每轮 40 题，从第 21 题开始切换数据库结构。
同一轮的各组题序相同，换题时清空对话。详细设置见[评测方法](../../scripts/clbench/METHOD.md)。

### 指标和对照条件

答对得 15 分减去 SQL 查询次数，答错得 0 分。每轮 **Reward** 为总分除以满分 600。
例如，查询三次后答对得 12 分。**答对率**只统计回答正确的比例。

- **无记忆**不会保留上题的对话和判分反馈。
- **MemOS 项目记忆**使用 `66f2fb78`，按 Harness、模型和轮次隔离空间。每题开始前检索，结束后写入问题、动作、SQL 结果和判分反馈，等待写入完成再换题。
- **Claude Code 原生记忆**通过提示引导模型读写记忆文件，并提供上一题的判分反馈。上题答错时可能包含正确答案。GPT-6-Luna 的文件工具还使用不同的调用接口。

### 结果和复核范围

- [主表](./results.md#reward-and-token-usage)按模型列出平均 Reward 和累计用量。跨 Harness 汇总对各模型和 Harness 等权，原生记忆单独比较。
- [逐轮结果](./results.md#results-by-run)给出每轮 Reward、均值、样本标准差和答对率。标准差的单位是百分点。
- [费用与答对率](./results.md#cost-and-accuracy)先对同轮两个模型的 Reward 等权平均，再按轮汇总。费用按历史单价估算。[相对变化](./results.md#relative-changes-from-no-memory)以同模型、同 Harness 的无记忆组为基准，用未舍入数据计算。
- [项目记忆用量](./results.md#project-memory-usage)分列作答、记忆生成和向量调用。经验草稿可能在入库前合并，可见比例按经验实际进入模型上下文的题次计算。

[逐轮数据](../../scripts/clbench/reference/historical.json)可重算主表。原始请求和服务日志没有随包分发。
部分请求缺少用量回执，历史原生记忆组在运行中途才加入文件工具上限，复测时则从首题启用。
详见[用量缺口、超时和重试](./results.md#coverage-and-limitations)及[复核说明](../../scripts/clbench/VALIDATION.md)。

## 提交结果

请提供评测版本、模型和记忆设置、任务覆盖范围、重试情况、计分规则及可复核的公开产物。
详见[结果提交规范](../../CONTRIBUTING.md#submitting-benchmark-results)。
