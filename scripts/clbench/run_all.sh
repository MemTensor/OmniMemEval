#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python || ! -f .env ]]; then
  echo '先运行 bash bootstrap.sh --with-cli，然后编辑 .env。' >&2
  exit 1
fi
batch=${1:-matrix-k5}
workers=${2:-4}
.venv/bin/python bench.py up
exec .venv/bin/python -u bench.py run --batch "$batch" --workers "$workers" --k 5 --harnesses icl codex claude --models ds luna --arms none full native
