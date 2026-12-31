#!/usr/bin/env bash
# Launch only on an explicit method or --all. Each method gets an isolated process.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if (( $# == 0 )) || [[ $1 == -h || $1 == --help ]]; then
  echo "Usage: bash scripts/run_paper.sh METHOD|--all [--workers N] [--work DIR] [--retry-incomplete] [--timelines ID,...]"
  echo "See tsb paper plan for method names. A live run incurs model charges."
  exit 0
fi
method=$1
shift
plan=$(PYTHONPATH=src python3.12 - "$method" <<'PY'
import sys
from teamstatebench.paper import CONFIGS
option = sys.argv[1]
if option != "--all" and option not in CONFIGS:
    raise SystemExit("Unknown paper method. See tsb paper plan.")
for key, spec in CONFIGS.items():
    if option in ("--all", key):
        print(key, spec.environment)
PY
)
while read -r key env; do
  if [[ ! -x work/venvs/$env/bin/tsb ]]; then
    echo "Run bash scripts/setup_paper.sh $env first." >&2
    exit 1
  fi
done <<< "$plan"
while read -r key env; do
  work/venvs/"$env"/bin/tsb paper run "$key" "$@" </dev/null
done <<< "$plan"
