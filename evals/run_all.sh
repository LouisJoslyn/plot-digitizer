#!/usr/bin/env bash
# Run every case (or those named) with one model, N at a time, then summarise.
#   evals/run_all.sh <model> [parallel=3] [case ...]
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
m=$1; par=${2:-3}; shift; shift || true
cases=("$@"); export CASES=${CASES:-$REPO/evals/examples}
[ ${#cases[@]} -eq 0 ] && cases=($(ls "$CASES"))
OUT=$REPO/evals/runs
printf "%s\n" "${cases[@]}" | xargs -P "$par" -I{} "$REPO/evals/run_eval.sh" {} "$m" "$OUT" > /dev/null 2>&1
"$REPO/.venv/bin/python" "$REPO/evals/summary.py" "$OUT" "$m" "${cases[@]}"
