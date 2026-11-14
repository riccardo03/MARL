#!/bin/bash
# Launch the MultiClusterQ grid (every sharing mode x seeds) in parallel from
# the repository root.
# Output: OUTPUT/MultiCluster/<cluster_env>/<run>/   Logs: logs/MultiCluster/<run>.log
# Usage:  ./run_multicluster.sh                 (whole grid)
#         ./run_multicluster.sh average         (only runs whose name matches)
#         CLUSTERS=2 SEEDS="28 29" ITERATIONS=2000 ./run_multicluster.sh
# Jobs are started with nohup, so they survive the SSH session closing.

cd "$(dirname "$0")" || exit 1
PY="$PWD/.venv/bin/python"

CLUSTER_ENV="${CLUSTER_ENV:-Combined_Reward}"
CLUSTERS="${CLUSTERS:-4}"
SEEDS="${SEEDS:-28 29 30}"
ITERATIONS="${ITERATIONS:-8000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-500}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-1000}"
FILTER="${1:-.}"  # regular expression on the run name

VARIANTS=(
  "--sharing none"
  "--sharing params"
  "--sharing buffer"
  "--sharing average --average-topology full"
  "--sharing average --average-topology ring"
  "--sharing mixer --mixer vdn"
  "--sharing mixer --mixer qmix"
)

# One CPU thread per run: many runs share the machine.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs/MultiCluster
for seed in $SEEDS; do
  for variant in "${VARIANTS[@]}"; do
    name="$(echo "$variant" | sed 's/--[a-z-]* //g; s/ /-/g')_n${CLUSTERS}_seed${seed}"
    [[ "$name" =~ $FILTER ]] || continue
    log="logs/MultiCluster/${CLUSTER_ENV}_${name}.log"
    # shellcheck disable=SC2086  # the variant holds several arguments
    nohup "$PY" -m MultiCluster $variant \
      --cluster-env "$CLUSTER_ENV" --clusters "$CLUSTERS" --seed "$seed" \
      --iterations "$ITERATIONS" --eval-interval "$EVAL_INTERVAL" \
      --checkpoint-interval "$CHECKPOINT_INTERVAL" > "$log" 2>&1 &
    echo "Started $name (pid $!) -> $log"
  done
done
echo
echo "Status:   ps -o pid,etime,cmd -u \$USER | grep 'MultiCluster' | grep -v grep | wc -l"
echo "Progress: grep -h last_iteration OUTPUT/MultiCluster/$CLUSTER_ENV/*/*/exp_progress.json"
