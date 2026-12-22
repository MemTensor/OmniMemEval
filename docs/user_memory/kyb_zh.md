# KYB 用户记忆适配器

[English](./kyb.md)

`kyb` 适配器面向自托管 [KYB](https://github.com/alex09x/kyb) 0.10.10
HTTP API（MIT）。2026-12-22 的真实服务冒烟测试已通过，详情见下文。
本次集成不提交基准分数。

## 安装

在 Python 3.11 或 3.12 虚拟环境中，评测安装 `requirements_user_memory.txt`，
离线测试安装 `requirements-dev.txt`。适配器使用已有的 `requests`，无需 KYB Python SDK。

按照上游部署说明启动 KYB 0.10.10，使用**全新、可丢弃的基准数据目录和独立服务实例**。
不要连接个人或生产知识库。复制模板：

```bash
cp env_examples/.env.kyb .env.kyb
```

填写独立实例的地址；启用认证时填写具有写入角色的令牌。运行评测前填写回答与评分凭据。
仅对可丢弃实例设置 `KYB_ALLOW_DELETE=true`，因为运行器可能在导入前清理用户。
模板默认关闭删除并留空地址，避免自动连接已有的本地生产服务。

## 配置与行为

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `KYB_BASE_URL` | 必填 | 显式 HTTP(S) 地址，不允许 URL 凭据、查询或片段 |
| `KYB_API_TOKEN` | 空 | Bearer 令牌；仅无认证服务可留空 |
| `KYB_CHUNK_CHARS` | `1500` | 每条正文最大字符数，最小为 `200` |
| `KYB_QPS` | `0` | 客户端请求速率上限，`0` 关闭限流 |
| `KYB_TIMEOUT` | `60` | 每次 HTTP 请求超时秒数 |
| `KYB_ALLOW_DELETE` | `false` | 显式允许按用户撤回 |
| `KYB_DELETE_MAX_PAGES` | `100` | 清理页数上限，每页最多 200 条，另加最终探测 |
| `TOPK` | 模板为 `20` | 运行器传入的检索数量 |
| `LLM_WORKERS` | 模板为 `10` | 运行器并发数 |
| `ANSWER_MODEL` / `ANSWER_BASE_URL` / `ANSWER_API_KEY` | 模板为 `gpt-4.1-mini`、OpenAI 地址、占位符 | 回答生成 |
| `EVAL_MODEL` / `EVAL_BASE_URL` / `EVAL_API_KEY` | 模板为 `gpt-4o-mini`、OpenAI 地址、占位符 | 评分 |

回答与评分模型只是模板配置；适配器自身不调用模型。KYB 保存带角色标签的原始文本，
不执行提取或摘要。短轮次合并存储，超长轮次按字符切分且不丢失文本。
首个可用 `chat_time` 用于标题和 ISO `event_date`；会话键参与确定性条目键的生成。
同一批数据重复提交使用同样的键。多条写入不具有事务性，失败时可能保留部分条目。

检索使用 `GET /search`，传入 `q`、用户精确标签、`limit` 和 `deadlines=false`，
按服务端顺序返回标题与正文。用户标签为 `omni-` 加精确用户 ID 的 SHA-256 前 24 位十六进制摘要，
大小写和空白均有意义。返回的键前缀越界或标签冲突时会报错。
标签只是过滤条件，**不是权限边界**；令牌可以访问其他用户的条目。
不可信租户应使用不同实例。

检索使用服务端词法索引，以及已配置的语义能力。适配器不选择或安装嵌入模型。
每次真实运行都应记录服务端模型标识、版本与检索配置；仅词法检索时须明确说明。
英文输入原样存储，英文语义检索效果取决于服务端模型对英文的支持，适配器不翻译。
原始轮次检索和不同服务端或模型配置会影响与提取型适配器的可比性。

## 清理与失败处理

`delete(user_id)` 以空查询枚举该用户标签，且只对匹配适配器键的条目调用
`DELETE /knowledge/{key}`。删除前验证整页，拒绝不安全的键和重复页，并在配置的页数上限停止。
失败可能留下部分清理结果，重试前应排查。删除用户 A 后，用户 B 必须仍可检索。

撤回会使条目从当前读取中消失，但**文本仍保留在 KYB 的 Git 历史中**。
如需物理销毁，应停止独立服务并按部署清理流程仅移除其可丢弃数据目录。
不要通过适配器删除共享存储或改写生产历史。

HTTP 失败、传输错误、无效 JSON 和检索结构错误均抛出异常。适配器不自动重试，
不记录响应正文或认证数据。排查时保留脱敏元数据，不保存私有响应。
部分写入失败后，重试相同批次会复用原有键。`await_indexing()` 检查全服务的
`vectors_pending` 并在超时时报错，其他用户的向量任务也可能造成等待。
单次请求仍使用 `KYB_TIMEOUT`，即使索引轮询的截止时间更短。

## 验证

离线测试仅使用合成数据：

```bash
python -m pytest -q scripts/tests/unit/test_kyb_client.py scripts/tests/unit/test_search_helpers.py
python scripts/check_doc_links.py
```

发布真实结果前，在可丢弃实例中记录 KYB 版本、评测代码提交、脱敏配置、服务端模型和日期。
使用 `KybClient` 为 `smoke-a` 写入
`[{"role": "user", "content": "The synthetic kite is blue"}]`，
为 `smoke-b` 写入不同的合成事实；分别检索，重复写入以检查键复用，撤回 `smoke-a`，
确认 `smoke-b` 仍可检索。另加入超长合成轮次并等待索引完成。
这只是小范围冒烟检查，不是完整评测。验证后可运行完整 LoCoMo：

```bash
bash scripts/run_locomo_eval.sh --lib kyb --env .env.kyb
```

### 已记录的真实服务冒烟检查

2026-12-22，在 OmniMemEval 基线 `f3d8d35c` 上测试了适配器，环境为 Linux ARM64、
Python 3.12。官方 KYB 0.10.10 服务在回环地址运行，使用空的临时存储，
该隔离实例未启用认证。嵌入模型为 BGE base English v1.5 int8
（`Xenova/bge-base-en-v1.5`，修订版
`4d6cd88e18e51a5e020c2c305726d76ada9c03cf`），配置为 `KYB_ALLOW_DELETE=true`、
`KYB_CHUNK_CHARS=1500`（每条 1,500 字符）。

两个合成用户在相同会话键下写入不同事实，各自检索到了自己的事实。
重试写入后只有一条结果。超长轮次被拆为两条，末尾文字仍可检索。
移除一个用户后，另一个用户仍可检索。这是一次真实服务功能冒烟检查，
不属于经过评分的评测，也未提交分数。
