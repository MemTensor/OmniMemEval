# Shilu 适配器

本适配器将 OmniMemEval 的 **User Memory** 评测流水线接入本地 [Shilu](https://github.com/shilu-rs/shilu)（`v0.5.0`）Rust + SQLite 记忆引擎。

## 概览

- **后端标识：** `shilu`
- **支持版本：** `0.5.0`（`GNU AGPL-3.0-only`，写时零 LLM 调用、默认零纯文本向量库、双时态坐标、原生 S7 轮次硬邻接链与按单元密码学硬擦除）
- **入库方式：** 通过 `shilu import --jsonl -` 将每个会话打包为原样 `SourceRevision`，附带 S7 轮次邻接锚点（`session_thread`、`turn_id`、`prev_turn`）、归一化 `speaker`/`actor` 元数据、精确双时态 `observed_us`/`occurred_from`/`occurred_to`、确定性 `idempotency_key` 与按用户绑定的 `logical` 标记。
- **检索方式（默认 `SHILU_READ_MODE=adapter`）：** 接入 `shilu-adapter`（常驻 `shilu serve --stdio` 协议客户端 + `Adapter.read` + `format_evidence_packet`）：
  - **≤256 KiB / ≤4,000 条无损全读（`SHILU_READ_WHOLE_IF_FITS=1`）：** 已授权原件同时满足 `≤256 KiB` 且 `≤4,000` 条见证时原样无损交付全库。
  - **覆盖优先深读（`SHILU_COVERAGE_FIRST=1`、`SHILU_DEEP_READ=1`）：** 确定性分面拆解、用户原话/时间窗/规则互补通道（LongMemEval 自动透传 `question_date` 作为 `now_us`）、S7 邻接展开（`context_ws`）与反长文稀释 RRF 排序，未设显式 `SHILU_MAX_BYTES` 时隐式深读上限按 `min(64 KiB, effective_window_tokens * 2)` 扩展，附带 SHA-256 核验且 `derived_bytes_to_reader == 0`（显式 `SHILU_MAX_BYTES` 仅适用于 `adapter` 模式，范围 `1..65536`，精简 `cli` 模式不设聚合字节上限）。注意 `SHILU_DEEP_READ=1` 与 `SHILU_NAV_SIDECAR=1` 依赖 `SHILU_COVERAGE_FIRST=1`（开启侧车且关闭 coverage 时初始化直接报错）。关闭 `SHILU_COVERAGE_FIRST=0` 时，若 `SHILU_READ_WHOLE_IF_FITS=1` 且库满足 `≤256 KiB` 及 `≤4,000` 条见证，无损全读仍会独立生效；仅在未命中全读且未显式设置 `SHILU_MAX_BYTES` 时才回落到默认 `16 KiB` 预算。
  - **可选纯坐标语义侧车（`SHILU_NAV_SIDECAR=1`，默认关闭）：** 仅通过 `Adapter(nav_port=...)` 挂载外部 `extras/semantic-nav-sidecar`，仅返回正整数见证 ID，缓存严格隔离在 `<user_dir>/.nav_sidecar`。
  - **精简 CLI 回退（`SHILU_READ_MODE=cli`）：** 可选纯二进制模式（`shilu locate --json -` + `shilu open --json -`），无需 `shilu-adapter` 包。
- **用户隔离与擦除：** 每个 `user_id` 确定性映射到独立目录 `<SHILU_STORE_DIR>/<slug>-<sha256_16>/`。`delete(user_id)` 先跨实例关闭该用户的常驻读连接，执行两阶段密码学硬擦除（`shilu forget --logical <tag> --expected <plan>`），落盘可由 `shilu verify`（`live=0`）复验的擦除回执以支持中断后安全重试，清理 `.nav_sidecar/` 后再移除目录，不影响其他用户。

## 前置条件

1. 从固定 `v0.5.0` 源码标签编译安装 `shilu` 与 `shilu-adapter`（不使用浮动 `main/install.sh`，确保版本可复现；注意非本机复现需等待 `github.com/shilu-rs/shilu` 公开打标 `v0.5.0`）：

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/shilu-rs/shilu.git
cd shilu
cargo build --release --locked -p shilu
python -m pip install ./packages/shilu-adapter
# 可选：将 SHILU_BINARY 指向 ./target/release/shilu（或安装至 PATH）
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

## 有界真机冒烟验证记录

已基于本机 `Shilu 0.5.0` 正式二进制与 `shilu-adapter 0.5.0`（`SHILU_READ_MODE=adapter`、`SHILU_TRANSPORT_MODE=serve`、`SHILU_COVERAGE_FIRST=1`、`SHILU_READ_WHOLE_IF_FITS=1`、`SHILU_DEEP_READ=1`、`SHILU_NAV_SIDECAR=0`，未调用作答/裁判 LLM）完成验证：

- **有界流式冒烟：** 40 条合成样本在 `ulimit -n 64` 下运行官方 `run_lme_eval.sh --lib shilu --streaming 1 --to-step 2` 全部 `40/40` 完成，零文件描述符泄漏、零残留 `shilu serve` 子进程。
- **双用户隔离与擦除回归：** 实测含日期与无日期入库、无损全读（`exhausted=true`）、LoCoMo 单份上下文无重复、S7 `context_ws` 邻接展开、`question_date` 时间窗、`SHILU_MAX_BYTES` 严格字节上限、4 项失败场景 fail-closed 保留数据以及 `forget` 确认后中断目录删除的安全重试。
