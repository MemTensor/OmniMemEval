# Collaborative Memory Evaluation（协作记忆评测）结果

[English / 完整结果表](./results.md) · [文档索引](../README_zh.md)

数值表统一维护在[英文结果页](./results.md)。本页说明指标、对照条件和复核范围。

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

## 提交结果

请提供评测版本、模型和记忆设置、任务覆盖范围、重试情况、计分规则及可复核的公开产物。
详见[结果提交规范](../../CONTRIBUTING.md#submitting-benchmark-results)。
