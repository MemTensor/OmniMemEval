#!/usr/bin/env bash
# Create one environment per incompatible SDK. This step downloads packages only.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
python3.12 -c 'import platform, sys
if sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit("Use a Linux x86-64 host for the study environments.")'
if (( $# == 0 )); then
  echo "Usage: bash scripts/setup_paper.sh --all | base [mem0 letta hindsight everos rag]" >&2
  exit 2
fi
if [[ $1 == --all ]]; then
  set -- base mem0 letta hindsight everos rag
fi
for env in "$@"; do
  case "$env" in
    base|mem0|letta|hindsight|everos|rag) ;;
    *) echo "Unknown environment: $env" >&2; exit 2 ;;
  esac
  target="work/venvs/$env"
  if [[ -f "$target/.tsb-ready" ]]; then
    unlink "$target/.tsb-ready"
  fi
  python3.12 -m venv "$target"
  "$target/bin/python" -m pip install -e .
  "$target/bin/python" -m pip install -r "environments/requirements/$env.txt"
  "$target/bin/python" -m pip check
  case "$env" in
    base|rag) encoding=o200k_base ;;
    mem0|everos) encoding=cl100k_base ;;
    *) encoding="" ;;
  esac
  if [[ -n "$encoding" ]]; then
    "$target/bin/python" -c "import tiktoken; tiktoken.get_encoding('$encoding')"
  fi
  touch "$target/.tsb-ready"
done
