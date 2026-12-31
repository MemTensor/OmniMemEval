#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON:-python3}" -c 'import sys; assert sys.version_info >= (3,13), "请用 Python 3.13 或 3.14"'
"${PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
if [[ ! -f .env ]]; then install -m 600 .env.example .env; fi
mkdir -p bin
if [[ "${1:-}" == "--with-cli" ]]; then
  .venv/bin/python install_codex.py
  .venv/bin/python install_claude.py
fi
.venv/bin/python bench.py data
.venv/bin/python bench.py selftest
echo "请编辑 .env。若只测 ICLSystem，可跳过 CLI。全量运行需配置 CODEX_BIN 和 CLAUDE_BIN。"
