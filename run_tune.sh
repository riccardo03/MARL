#!/bin/bash
# Hyperparameter search of every multi-cluster mode, both cluster
# environments (MultiCluster/tune.py), from the repository root.
# WORKERS processes run in parallel (one CPU core each): Optuna search until
# SEARCH_UNTIL, then the best configurations are retrained with 5 seeds until
# VALIDATE_UNTIL, then the report is written.
# Output: OUTPUT_TUNE/ (best_hparams.json, summary.csv, logs, runs)
# Usage:  SEARCH_UNTIL="2026-12-01 19:45" VALIDATE_UNTIL="2026-12-01 23:15" \
#           WORKERS=30 ./run_tune.sh
# Status: .venv/bin/python -m MultiCluster.tune status
# Stop:   pkill -u "$USER" -f "MultiCluster.tune worker"; then the runs:
#         pkill -u "$USER" -f "m MultiCluster --"
# Jobs are started with nohup, so they survive the SSH session closing.

cd "$(dirname "$0")" || exit 1
export PY="$PWD/.venv/bin/python"
export WORKERS="${WORKERS:-30}"
export SEARCH_UNTIL="${SEARCH_UNTIL:?set SEARCH_UNTIL=\"YYYY-MM-DD HH:MM\"}"
export VALIDATE_UNTIL="${VALIDATE_UNTIL:?set VALIDATE_UNTIL=\"YYYY-MM-DD HH:MM\"}"
export HARD_DEADLINE="${HARD_DEADLINE:-}"
export TUNE_ROOT="${TUNE_ROOT:-$PWD/OUTPUT_TUNE}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$TUNE_ROOT/workers"
"$PY" -m MultiCluster.tune status > "$TUNE_ROOT/workers/init.log" 2>&1 || {
  echo "Initialisation failed, see $TUNE_ROOT/workers/init.log"; exit 1; }

nohup bash -c '
  for i in $(seq 0 $((WORKERS - 1))); do
    "$PY" -m MultiCluster.tune worker --worker-id "$i" \
      --search-until "$SEARCH_UNTIL" --validate-until "$VALIDATE_UNTIL" \
      ${HARD_DEADLINE:+--hard-deadline "$HARD_DEADLINE"} \
      > "$TUNE_ROOT/workers/worker_$i.log" 2>&1 &
    sleep 8  # staggered start: Ray start-up, studies picked one at a time
  done
  wait
  "$PY" -m MultiCluster.tune report > "$TUNE_ROOT/report.log" 2>&1
' > "$TUNE_ROOT/workers/launcher.log" 2>&1 &
echo "Started $WORKERS workers (launcher pid $!): search until $SEARCH_UNTIL," \
     "validation until $VALIDATE_UNTIL"
echo "Status: $PY -m MultiCluster.tune status"
echo "Logs:   $TUNE_ROOT/workers/  $TUNE_ROOT/logs/"
