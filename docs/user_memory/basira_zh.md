# Basira 用户记忆适配器

[English](./basira.md)

`--lib basira` 使用托管的 [Basira Data API v1](https://basira.sawm.io/openapi.json)。
每次运行都会为每个评测用户分配独立的服务实体。请使用可清理的专用测试空间。
在线操作会向 Basira 发送数据，并可能消耗额度。

## 安装与配置

在仓库根目录使用 Python 3.11 或 3.12 虚拟环境。可选的 Python SDK 是一个独立模块，
导入前请先核对校验值。

```bash
python -m pip install -r requirements-dev.txt 'httpx>=0.27,<1'
mkdir -p .local/basira-sdk
sdk=.local/basira-sdk/basira_client.py
curl -fsSL https://basira.sawm.io/static/sdk/1.3.1/basira_client.py -o "$sdk" &&
  echo "42aeb5c5b770493e415b59e3066dc271bac3c7923f83f250bdb3a8bd0b126641  $sdk" | shasum -a 256 -c - &&
  export PYTHONPATH="$PWD/.local/basira-sdk${PYTHONPATH:+:$PYTHONPATH}"
cp env_examples/.env.basira .env.basira
```

若校验失败，请停止操作。每次打开新终端时都需导出相同的 SDK 路径。
请在本地的[模板](../../env_examples/.env.basira)副本中填写以下参数。

| 参数 | 用途 |
| --- | --- |
| `BASIRA_SPACE_ID` | 测试空间 ID。 |
| `BASIRA_API_KEY` | 该空间的服务密钥，测试主体需要 `entities:write`、`entities:delete`、`events:write`、`jobs:read` 和 `memory:recall`。删除实体还需对空间根资源具有明确的管理员授权。请在运行前核对权限。 |
| `BASIRA_RUN_ID` | 每次运行使用全新的标识符，同一次运行的各个阶段保持不变。 |
| `BASIRA_STATE_DIR` | 保存 SQLite 用户与实体映射的私有目录，默认为 `.local/basira`。同一次运行的所有进程必须共享此目录，直至清理完成。 |

## 验证适配器

离线测试使用模拟服务，无需凭据。

```bash
python -m pytest -q scripts/tests/unit -k basira
```

如需进行在线验证，请导出本人填写的本地配置。以下命令会创建两个模拟用户，并**删除测试实体**。

```bash
set -a
. ./.env.basira
set +a
python -m scripts.basira_smoke --live
```

默认使用 `limit=5`。测试原生自适应召回时请使用新的运行标识符。

```bash
BASIRA_RUN_ID="$(python -c 'import uuid; print(uuid.uuid4().hex)')" python -m scripts.basira_smoke --live --adaptive
```

使用 `--adaptive` 时，每次读取（包括删除后的访问检查）都只发送 `depth="adaptive"`，
不设置 `limit` 或 `max_depth`。适配器检查每个成功响应的 `depth_mode` 和所有分页。
即使后续读取成功，先前缺失的值仍会导致验证失败。程序不会自动切换为固定条数召回。

验证程序以同一事实键为两个用户分别写入不同的值，调用 `write_assertion` 并设置
`declared_revision`，显式更新用户 A 的值，再分别检查两人的值。删除 A 后，
验证 B 的原值仍然可查。此过程无需回答模型或评分模型。

### 托管服务双用户验证

SAWM 于 2026-12-31 07:10:10–07:14:47 UTC 在托管的 Basira Cloud 上执行了此验证。
根据 SAWM 的部署记录，服务版本为 366，使用 Data API v1、SDK 1.3.1、
Python 3.11.14 和 httpx 0.29.0。每次验证在同一服务主体下创建两个新实体，
两者使用相同的会话键和事实键。验证过程未使用回答模型或评分模型。

7 次自适应验证均返回预期值，共 49/49。其中 4 次使用默认 HTTP 设置，
3 次为每个请求设置 `Connection: close`。固定上限为 5 的验证返回了全部 7 个预期值。
写入代码后客户端未额外等待。8 次验证均完整执行。

A 和 B 的包裹标签分别为 ORCHID92 和 MAPLE73，初始代码为 AMBER17 和 COBALT86。
显式更新 A 后，A 返回 JADE42，B 仍返回 COBALT86。删除 A 后，A 的读取返回 HTTP 403，
B 仍返回 COBALT86。每次验证都核对了两份删除回执。没有发现被替换的代码或其他用户的测试标记。

此验证仅覆盖同一账户内的实体隔离，不衡量不同凭据之间的隔离、自动识别更新的能力或基准分数。

## 基准评测行为

进行完整[用户记忆评测](./README_zh.md)时，请安装 `requirements_user_memory.txt`，
配置回答模型和评分模型，并向运行脚本传入 `--lib basira --env .env.basira`。

- 导入时通过 `events_batch` 将每条消息写为一个文档，保留已有的会话和时间信息，
  等待所有任务完成的时限为 300 秒。适配器不会自动提取事实或指定修订版本。
- 检索参数 `top_k` 的范围为 1 到 320。适配器按服务端的顺序返回当前记忆片段，
  并核对空间、实体、结果数量和证据的完整性。
- `delete(user_id)` 仅对该用户映射的实体调用 `delete_entity`。清理成功前需妥善保存
  本地映射。删除映射不会清除托管数据。没有映射时，清理操作不会发出请求，也不会生成回执。若删除实体失败，适配器会保留映射供排查。

双用户验证不代表 LongMemEval-S 评测分数。如开展完整评测，请单独提交
[配置和逐题记录](../../CONTRIBUTING.md#submitting-benchmark-results)。
