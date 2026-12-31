#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() {
    cat <<'EOF'
Usage: ./scripts/run_collaborative_eval.sh {teamstatebench|clbench} {plan|smoke|run} [options]

Preview a regular run with plan, or add --plan to smoke for a single-task preview.
Both smoke and run can spend model quota. Only run schedules full evaluations.

  ./scripts/run_collaborative_eval.sh teamstatebench plan --memory bm25 --timelines WR-09
  ./scripts/run_collaborative_eval.sh teamstatebench smoke --memory bm25 grep --plan
  ./scripts/run_collaborative_eval.sh clbench plan --k 1
  ./scripts/run_collaborative_eval.sh clbench smoke --models ds --harnesses icl --arms none --plan

Uses each benchmark's .venv by default. Set PYTHON to select a different interpreter.
See docs/collaborative_memory/README.md for dependencies, model routes and MemOS setup.
EOF
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    teamstatebench|clbench) benchmark="$1" ;;
    *) usage >&2; exit 2 ;;
esac
case "${2:-}" in
    plan|smoke|run) mode="$2" ;;
    *) usage >&2; exit 2 ;;
esac
shift 2
root="$scripts/$benchmark"
python="${PYTHON:-$root/.venv/bin/python}"
if [[ -z "${PYTHON:-}" && ! -x "$python" ]]; then python=python3; fi

if [[ "$benchmark" == teamstatebench ]]; then
    if [[ "$mode" == smoke ]]; then
        exec "$python" "$scripts/collaborative_memory/preset_sample.py" "$@"
    fi
    export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$mode" == plan ]]; then set -- --plan "$@"; fi
    exec "$python" -m teamstatebench run "$@"
elif [[ "$mode" == smoke ]]; then
    exec "$python" "$scripts/collaborative_memory/cl_preset_sample.py" "$@"
else
    exec "$python" "$root/bench.py" "$mode" "$@"
fi
