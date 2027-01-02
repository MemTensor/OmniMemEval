# Shilu 适配器

本适配器将 OmniMemEval 的 **User Memory** 评测流水线接入本地 [Shilu](https://github.com/shilu-rs/shilu)（`v0.5.2`）Rust + SQLite 记忆引擎。

## 概览

- **后端标识：** `shilu`
- **支持版本：** `0.5.2`（`GNU AGPL-3.0-only`，写时零 LLM 调用、默认零纯文本向量库、双时态坐标、原生 S7 轮次硬邻接链与按单元密码学硬擦除）
- **入库方式：** 通过 `shilu import --jsonl -` 将每个会话打包为原样 `SourceRevision`，附带 S7 轮次邻接锚点（`session_thread`、`turn_id`、`prev_turn`）、归一化 `speaker`/`actor` 元数据、精确双时态 `observed_us`/`occurred_from`/`occurred_to`、确定性 `idempotency_key` 与按用户绑定的 `logical` 标记。
- **检索方式（默认 `SHILU_READ_MODE=adapter`）：** 接入 `shilu-adapter`（常驻 `shilu serve --stdio` 协议客户端 + `Adapter.read` + `format_evidence_packet`）：
  - **无损全读（`SHILU_READ_WHOLE_IF_FITS=1`）：** 默认在已授权原件不超过 256 KiB 且见证不超过 4,000 条时全读。显式设置 `SHILU_MAX_BYTES` 会替换默认字节上限。
  - **覆盖优先深读（`SHILU_COVERAGE_FIRST=1`、`SHILU_DEEP_READ=1`）：** 确定性分面拆解、用户原话/时间窗/规则互补通道（LongMemEval 自动透传 `question_date` 作为 `now_us`）、S7 邻接展开（`context_ws`）与反长文稀释 RRF 排序，未设显式 `SHILU_MAX_BYTES` 时隐式深读上限按 `min(64 KiB, effective_window_tokens * 2)` 扩展，附带 SHA-256 核验且 `derived_bytes_to_reader == 0`。设置 `SHILU_COVERAGE_FIRST=0` 后，符合条件的全读仍可生效。其他读取在未显式设置上限时回落到 16 KiB。
  - **可选纯坐标语义侧车（`SHILU_NAV_SIDECAR=1`，默认关闭）：** 仅通过 `Adapter(nav_port=...)` 挂载外部 `extras/semantic-nav-sidecar`，仅返回正整数见证 ID，缓存严格隔离在 `<user_dir>/.nav_sidecar`。
  - **精简 CLI 回退（`SHILU_READ_MODE=cli`）：** 可选纯二进制模式（`shilu locate --json -` + `shilu open --json -`），无需 `shilu-adapter` 包。
- **用户隔离与擦除：** 每个 `user_id` 确定性映射到独立目录 `<SHILU_STORE_DIR>/<slug>-<sha256_16>/`。`delete(user_id)` 先跨实例关闭该用户的常驻读连接，执行两阶段密码学硬擦除（`shilu forget --logical <tag> --expected <plan>`），落盘可由 `shilu verify`（`live=0`）复验的擦除回执以支持中断后安全重试，清理 `.nav_sidecar/` 后再移除目录，不影响其他用户。

## 前置条件

1. 在 OmniMemEval 根目录下，使用固定版本的 Shilu 源码构建二进制并安装同版本的适配器。以下克隆命令需等公开仓库发布 `v0.5.2` 标签后使用。已有该版本源码时可跳过克隆，按实际路径替换 `../shilu`。

```bash
git clone --branch v0.5.2 --depth 1 https://github.com/shilu-rs/shilu.git ../shilu
(cd ../shilu && cargo build --release --locked -p shilu)
python -m pip install ../shilu/packages/shilu-adapter
../shilu/target/release/shilu --version
```

2. 复制无凭据模板。

```bash
cp env_examples/.env.shilu .env.shilu
```

3. 使用上述构建产物时，在 `.env.shilu` 中设置 `SHILU_BINARY=../shilu/target/release/shilu`，按需配置 `SHILU_STORE_DIR`，并填写 `ANSWER_*` 与 `EVAL_*` 模型参数。

## 配置变量

详见英文配置表 [Shilu Adapter](./shilu.md#configuration-variables)。

### 大规模 Tier A 评测的读取预算

默认 `SHILU_WIDE_BUDGET=0`，显式设置的 `SHILU_MAX_BYTES` 必须在 `1..65536` 范围内。设置 `SHILU_WIDE_BUDGET=1` 后范围扩展到 `1..262144`。要将预算设为 128 KiB，请在 `.env.shilu` 中设置以下两项。

```dotenv
SHILU_WIDE_BUDGET=1
SHILU_MAX_BYTES=131072
```

- `SHILU_MAX_BYTES` 留空时，宽预算开关不改变自动预算。基础读取为 16 KiB，深读最高 64 KiB，符合条件的全读最高 256 KiB。精简 `cli` 模式不使用此上限。
- 显式上限也限制全读。部分读取时，若来源概要给出正数 `total_bytes`，证据打包预算为 `min(SHILU_MAX_BYTES, max(64 KiB, total_bytes // 8))`。例如，768 KiB 的库在上述设置下最多打包 96 KiB。格式化后的结果仍受 `SHILU_MAX_BYTES` 限制。
- 宽预算与语义侧车可独立开启。任一功能开启时都必须设置 `SHILU_READ_MODE=adapter` 和 `SHILU_COVERAGE_FIRST=1`，否则客户端初始化报错。

### 可选的本地 embeddinggemma 侧车

默认 `SHILU_NAV_SIDECAR=0`。如需开启，先准备好 `llama-server` 和本地 `embeddinggemma-2-Q8_0.gguf` 文件。安装侧车依赖，将下方模型路径替换为实际路径，在单独的终端启动服务。

```bash
python -m pip install -r ../shilu/extras/semantic-nav-sidecar/requirements.txt
llama-server -m /path/to/embeddinggemma-2-Q8_0.gguf --embedding --pooling mean \
  --host 127.0.0.1 --port 19351 -c 32768 -np 4 -b 8192 -ub 8192
```

在 `.env.shilu` 中设置以下变量。`SHILU_NAV_SIDECAR_PATH` 指向包含 `semantic_nav.py` 的目录，若该目录已在 `PYTHONPATH` 中则可留空。

```dotenv
SHILU_NAV_SIDECAR=1
SHILU_NAV_EMBED_URL=http://127.0.0.1:19351
SHILU_NAV_EMBED_MODEL=embeddinggemma-2-Q8_0
SHILU_NAV_SIDECAR_PATH=../shilu/extras/semantic-nav-sidecar
SHILU_NAV_TOP_K=64
SHILU_NAV_BATCH_SIZE=4
SHILU_NAV_WORKERS=4
```

侧车将查询和原文片段发送到本机的 `/v1/embeddings` 接口，仅向适配器返回见证 ID。全读会跳过侧车检索。用小样本验证侧车时，可临时设置 `SHILU_READ_WHOLE_IF_FITS=0`，运行下方冒烟命令，验证后恢复为 `1`。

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

使用本机 `shilu 0.5.2` 和 `shilu-adapter 0.5.2` 验证，未调用作答或裁判模型。

- **使用默认预算，关闭侧车。** 在 `ulimit -n 64` 下通过 `run_lme_eval.sh --lib shilu --streaming 1 --to-step 2` 运行 40 条合成会话。40/40 均检索到预期内容，结束后未残留用户目录或测试用 `shilu serve` 进程。
- **启用 128 KiB 宽预算和本地侧车。** 关闭全读后，两名合成用户分别检索到各自的偏好，未混入另一人的内容。删除后两个用户目录及侧车缓存均已清理。

## 评测结果溯源

2027-01-02 至 2027-01-03（CST），Shilu 维护者在固定构建 `v0.5.2`（`shilu-v7@631b1866`，Release 二进制 `SHA-256: f7d22cb46c694e2dd7d2893eed0d29fd2ab76925be6098adedf8ea1f0d8aa2a0`）与 `OmniMemEval@408cd5bd`（官方 `scripts/utils/prompts.py` 零改动）上，使用同一份 `.env.shilu`（`SHILU_WIDE_BUDGET=1`、`SHILU_MAX_BYTES=131072`、本地 `embeddinggemma-2-Q8_0` 纯坐标侧车 `SHILU_NAV_TOP_K=64`，写期零 LLM 调用，零按榜开关）完成了全部 6 个榜单 `11,107 / 11,107` 题（`0` 失败、`0` 跳过、`0` 角色冲突、全部通过两阶段密码学硬擦除）。作答模型为 `gpt-6.3-astra (high)`（经 Codex CLI 单轮作答），5 项 LLM 评分榜裁判为 `Gemini Neon (Medium)`，`PersonaMem v2` 为官方确定性规则匹配。由于模型不同于推荐的 `gpt-4.1-mini` / `gpt-4o-mini` 基线，请结合披露配置对照阅读。完整数字表、数据集 SHA-256 与渲染/计费双口径 Token 明细见 [英文结果溯源](./shilu.md#result-provenance)，逐题公开核验包发布于 [Shilu `v0.5.2` GitHub Release](https://github.com/shilu-rs/shilu/releases/tag/v0.5.2)。
