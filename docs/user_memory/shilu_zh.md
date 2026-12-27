# Shilu 适配器

本适配器通过本地 CLI JSON 协议将 OmniMemEval 的 **User Memory** 评测流水线接入本地单二进制 [Shilu](https://github.com/shilu-rs/shilu)（`v0.3.3`）Rust + SQLite 记忆引擎。

## 概览

- **后端标识：** `shilu`
- **支持版本：** `0.3.3`（`GNU AGPL-3.0-only`，写时零 LLM 调用、零纯文本向量库、零额外 Python 依赖）
- **调用方式：** 本地 `shilu` 子进程
  - `shilu init`（为每个评测 `user_id` 初始化独立库目录）
  - `shilu import --jsonl -`（原样写入消息，附带双时态 `observed_us`/`occurred_from`/`occurred_to`、确定性 `idempotency_key` 与按用户绑定的 `logical` 标记）
  - `shilu locate --json -` 与 `shilu open --json -`（检索 top-k 见证并校验 SHA-256 与 `derived == false` 后返回原文）
  - `delete(user_id)` 先执行两阶段密码学硬擦除（`shilu forget --logical <tag> --expected <plan>`），再删除该用户独立目录
- **用户隔离：** 每个 `user_id` 确定性映射到独立目录 `<SHILU_STORE_DIR>/<slug>-<sha256_16>/`，删除单个用户不会影响其他用户。

## 前置条件

1. 安装 `shilu` `v0.3.3` 二进制（详见 [Shilu README](https://github.com/shilu-rs/shilu#readme)）：

```bash
curl -fsSL https://raw.githubusercontent.com/shilu-rs/shilu/main/scripts/install.sh | sh
```

2. 复制无凭据模板：

```bash
cp env_examples/.env.shilu .env.shilu
```

3. 如 `shilu` 不在 `PATH` 中则配置 `SHILU_BINARY`，按需配置 `SHILU_STORE_DIR`，并在 `.env.shilu` 中填写 `ANSWER_*` 与 `EVAL_*` 模型参数。

## 配置变量

详见英文配置表 [Shilu Adapter](./shilu.md#configuration-variables)。

## 示例命令

运行离线适配器单元测试：

```bash
python -m pytest -q scripts/tests/unit/test_shilu_client.py
```

运行 LongMemEval 单会话冒烟验证（仅入库 + 检索 + 清理，不调作答/裁判模型）：

```bash
./scripts/run_lme_eval.sh --lib shilu --env .env.shilu --version smoke_shilu \
  --streaming 1 --start-idx 0 --end-idx 0 --to-step 2
```

运行 LoCoMo 评测：

```bash
./scripts/run_locomo_eval.sh --lib shilu --env .env.shilu
```
