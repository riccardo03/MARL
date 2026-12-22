#!/bin/bash
# Overnight pipeline, from the repository root, with no interaction:
#   0. federated (FederatedTrainingExperiment, 4 clusters) with the tuned
#      hyperparameters of MultiClusterQ average-full (OUTPUT_TUNE/
#      best_hparams.json), started at once;
#   1. Optuna search of the RL4CC native gossip (8 clusters), the procedure
#      of MultiCluster/tune.py (MultiClusterRL4CC/tune_gossip.py): search
#      until SEARCH_UNTIL, validation of the best configurations with 5
#      seeds, report -> OUTPUT_TUNE_GOSSIP/best_hparams.json;
#   2. gossip with the hyperparameters found;
#   3. comparison with the MultiClusterQ tuned runs of the final training
#      (OUTPUT/MultiCluster/<env>/average-full*-tuned, average-ring*-tuned)
#      -> OUTPUT_RL4CC/MultiClusterRL4CC/comparison_tuned/.
# Final runs: both cluster environments, seeds 28-37 (those of the final
# training), 20 000 episodes, test set, evaluation every 2000 episodes.
# A failed run is renamed <run>_FAILED<k> and started again once.
# Output: OUTPUT_RL4CC/MultiClusterRL4CC/<env>/<run>/, OUTPUT_TUNE_GOSSIP/
# Logs:   logs/MultiClusterRL4CC/pipeline.log (this script),
#         logs/MultiClusterRL4CC/<env>_<run>.log (one per final run),
#         OUTPUT_TUNE_GOSSIP/workers/, OUTPUT_TUNE_GOSSIP/logs/ (search)
# Usage:  SEARCH_UNTIL="2026-12-18 05:30" VALIDATE_UNTIL="2026-12-18 09:00" \
#           nohup ./run_gossip_pipeline.sh > /dev/null 2>&1 &
# Status: .venv/bin/python -m MultiClusterRL4CC.tune_gossip status
#         tail logs/MultiClusterRL4CC/pipeline.log
# Stop:   pkill -u "$USER" -f run_gossip_pipeline.sh;
#         pkill -u "$USER" -f "MultiClusterRL4CC.tune_gossip worker";
#         pkill -u "$USER" -f "m MultiClusterRL4CC --"

cd "$(dirname "$0")" || exit 1
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
LOGDIR="$ROOT/logs/MultiClusterRL4CC"
LOG="$LOGDIR/pipeline.log"
OUT="${OUT:-OUTPUT_RL4CC}"
REFERENCE_ROOT="${REFERENCE_ROOT:-OUTPUT}"
FED_HPARAMS="${FED_HPARAMS:-OUTPUT_TUNE/best_hparams.json}"
export TUNE_ROOT="${TUNE_ROOT:-$ROOT/OUTPUT_TUNE_GOSSIP}"
SEEDS="${SEEDS:-28 29 30 31 32 33 34 35 36 37}"
CLUSTER_ENVS="${CLUSTER_ENVS:-Combined_Reward Delayed_Reward}"
EPISODES="${EPISODES:-20000}"
EVAL_EVERY="${EVAL_EVERY:-2000}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4000}"
SEARCH_WORKERS="${SEARCH_WORKERS:-16}"
VALIDATE_WORKERS="${VALIDATE_WORKERS:-14}"
MAX_JOBS="${MAX_JOBS:-20}"
RUN_TIMEOUT="${RUN_TIMEOUT:-12h}"

# ------------------------------------------------------------------ #
# One final run (called by xargs): retried once, unless timed out.
# ------------------------------------------------------------------ #
if [ "$1" = "run-one" ]; then
  shift
  log_file="$1"; run_dir="$2"; shift 2
  for attempt in 1 2; do
    start=$(date +%s)
    timeout "$RUN_TIMEOUT" "$PY" "$@" > "$log_file" 2>&1
    rc=$?
    minutes=$(( ($(date +%s) - start) / 60 ))
    if [ "$rc" -eq 0 ]; then
      echo "[$(date '+%F %T')] ok ($minutes min): $run_dir" >> "$LOG"
      exit 0
    fi
    echo "[$(date '+%F %T')] FAILED exit $rc ($minutes min, attempt" \
         "$attempt): $run_dir, log $log_file" >> "$LOG"
    [ -d "$run_dir" ] && mv "$run_dir" "${run_dir}_FAILED$attempt"
    cp "$log_file" "${log_file%.log}_FAILED$attempt.log"
    [ "$rc" -eq 124 ] && exit 1  # timeout: not retried
  done
  exit 1
fi

mkdir -p "$LOGDIR" "$TUNE_ROOT/workers"
exec >> "$LOG" 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
: "${SEARCH_UNTIL:?set SEARCH_UNTIL=\"YYYY-MM-DD HH:MM\"}"
: "${VALIDATE_UNTIL:?set VALIDATE_UNTIL=\"YYYY-MM-DD HH:MM\"}"
HARD_DEADLINE="${HARD_DEADLINE:-$(date -d "$VALIDATE_UNTIL 60 min" '+%Y-%m-%d %H:%M')}"
log "pipeline start (pid $$): search until $SEARCH_UNTIL, validation until" \
    "$VALIDATE_UNTIL, hard deadline $HARD_DEADLINE"

# Disk watch: the disk is shared and nearly full.
(
  while true; do
    avail=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
    [ "$avail" -lt 10 ] && log "WARNING: only ${avail} GB free on disk"
    sleep 900
  done
) &
DISK_WATCH=$!
trap 'kill $DISK_WATCH 2>/dev/null' EXIT

interval_of() {  # <hparams json> <env> <mode key>
  "$PY" -c 'import json, sys
print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]].get("average_interval", 10))' "$@"
}

# queue line: <log> <run dir> <python arguments...>
queue_line() {
  local env="$1" name="$2"; shift 2
  echo "$LOGDIR/${env}_${name}.log $ROOT/$OUT/MultiClusterRL4CC/$env/$name $*"
}

run_queue() {  # <queue file>
  xargs -P "$MAX_JOBS" -L 1 "$ROOT/run_gossip_pipeline.sh" run-one < "$1"
}

# ------------------------------------------------------------------ #
# 0. Federated, with the tuned hyperparameters of average-full
# ------------------------------------------------------------------ #
FED_QUEUE="$LOGDIR/pipeline_federated_queue.txt"
: > "$FED_QUEUE"
for env in $CLUSTER_ENVS; do
  interval=$(interval_of "$FED_HPARAMS" "$env" average-full) || {
    log "ERROR: no average-full hyperparameters for $env"; continue; }
  for seed in $SEEDS; do
    name="rl4cc-fed${interval}-tuned_n4_seed${seed}"
    queue_line "$env" "$name" -m MultiClusterRL4CC --protocol federated \
      --cluster-env "$env" --clusters 4 --seed "$seed" \
      --episodes "$EPISODES" --eval-every-episodes "$EVAL_EVERY" \
      --checkpoint-every-episodes "$CHECKPOINT_EVERY" \
      --best-hparams "$FED_HPARAMS" --output-root "$OUT" \
      --run-name "$name" >> "$FED_QUEUE"
  done
done
log "0. federated: $(wc -l < "$FED_QUEUE") runs started ($FED_QUEUE)"
run_queue "$FED_QUEUE" &
FED_PID=$!

# ------------------------------------------------------------------ #
# 1. Gossip hyperparameter search (MultiCluster/tune.py procedure)
# ------------------------------------------------------------------ #
"$PY" -m MultiClusterRL4CC.tune_gossip status > "$TUNE_ROOT/workers/init.log" 2>&1 || {
  log "ERROR: tune_gossip initialisation failed, see $TUNE_ROOT/workers/init.log"; }
worker_timeout=$(( $(date -d "$HARD_DEADLINE" +%s) + 1800 - $(date +%s) ))
WORKER_PIDS=()
for i in $(seq 0 $((SEARCH_WORKERS + VALIDATE_WORKERS - 1))); do
  extra=()
  [ "$i" -ge "$SEARCH_WORKERS" ] && extra=(--validate-only)
  timeout "$worker_timeout" "$PY" -m MultiClusterRL4CC.tune_gossip worker \
    --worker-id "$i" --search-until "$SEARCH_UNTIL" \
    --validate-until "$VALIDATE_UNTIL" --hard-deadline "$HARD_DEADLINE" \
    "${extra[@]}" > "$TUNE_ROOT/workers/worker_$i.log" 2>&1 &
  WORKER_PIDS+=($!)
  [ "$i" -lt "$SEARCH_WORKERS" ] && sleep 8  # staggered start, as run_tune.sh
done
log "1. gossip search: $SEARCH_WORKERS search + $VALIDATE_WORKERS validation-only workers"
wait "${WORKER_PIDS[@]}"
log "1. gossip search and validation finished"
"$PY" -m MultiClusterRL4CC.tune_gossip report > "$TUNE_ROOT/report.log" 2>&1
log "1. report (exit $?):"
cat "$TUNE_ROOT/report.log"

# ------------------------------------------------------------------ #
# 2. Gossip with the hyperparameters found
# ------------------------------------------------------------------ #
GOSSIP_QUEUE="$LOGDIR/pipeline_gossip_queue.txt"
: > "$GOSSIP_QUEUE"
for env in $CLUSTER_ENVS; do
  hparams="$TUNE_ROOT/best_hparams_${env}.json"
  "$PY" -c 'import json, sys
best = json.load(open(sys.argv[1]))[sys.argv[2]]["gossip"]
json.dump(best, open(sys.argv[3], "w"), indent=2)' \
    "$TUNE_ROOT/best_hparams.json" "$env" "$hparams" || {
    log "ERROR: no gossip hyperparameters for $env: its gossip runs are skipped"
    continue; }
  interval=$(interval_of "$TUNE_ROOT/best_hparams.json" "$env" gossip)
  log "2. gossip $env: $(tr -d '\n ' < "$hparams")"
  for seed in $SEEDS; do
    name="rl4cc-gossip${interval}-tuned_n8_seed${seed}"
    queue_line "$env" "$name" -m MultiClusterRL4CC --protocol gossip \
      --cluster-env "$env" --clusters 8 --seed "$seed" \
      --episodes "$EPISODES" --eval-every-episodes "$EVAL_EVERY" \
      --checkpoint-every-episodes "$CHECKPOINT_EVERY" \
      --hparams "$hparams" --output-root "$OUT" \
      --run-name "$name" >> "$GOSSIP_QUEUE"
  done
done
log "2. gossip: $(wc -l < "$GOSSIP_QUEUE") runs started ($GOSSIP_QUEUE)"
run_queue "$GOSSIP_QUEUE"
log "2. gossip runs finished"
wait "$FED_PID"
log "0. federated runs finished"

# ------------------------------------------------------------------ #
# 3. Comparison with the MultiClusterQ tuned runs
# ------------------------------------------------------------------ #
"$PY" -m MultiClusterRL4CC.compare --root "$OUT" \
  --reference-root "$REFERENCE_ROOT" --tag tuned \
  > "$LOGDIR/pipeline_compare.log" 2>&1
log "3. comparison (exit $?):"
cat "$LOGDIR/pipeline_compare.log"
log "pipeline end"
