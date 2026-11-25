#!/bin/bash
# Launch the multi-cluster grid (every MultiClusterQ sharing mode and both
# MultiClusterPPO critics x seeds) in parallel from the repository root.
# Output: OUTPUT/MultiCluster/<cluster_env>/<run>/   Logs: logs/MultiCluster/<run>.log
# Usage:  ./run_multicluster.sh                 (whole grid)
#         ./run_multicluster.sh average         (only runs whose name matches)
#         CLUSTERS=2 SEEDS="28 29" ITERATIONS=2000 ./run_multicluster.sh
#         GPU=1 PPO_GPU=1 ./run_multicluster.sh (GPU index; empty for CPU only)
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
# Device of the runs: GPU index, or empty for CPU only (default). The networks
# are small: measured on an A40 with 4 clusters, a single MultiClusterQ run is
# ~20% faster on the GPU, but 21 runs sharing it are ~2x slower than on the
# CPU (0.96 vs 0.45 s/iteration), and MultiClusterPPO is slower on the GPU
# even alone (one small forward pass per actor and env step). Each run takes
# one CPU core either way.
GPU="${GPU-}"
PPO_GPU="${PPO_GPU-}"

VARIANTS=(
  "--sharing none"
  "--sharing params"
  "--sharing buffer"
  "--sharing average --average-topology full"
  "--sharing average --average-topology ring"
  "--sharing mixer --mixer vdn"
  "--sharing mixer --mixer qmix"
  "--algorithm ppo --critic shared"
  "--algorithm ppo --critic separate"
)
# MultiClusterPPO collects 4x the episodes per iteration of MultiClusterQ
# (PPO_TRAINING_CONFIG vs TRAINING_CONFIG): divide its iteration counts by 4
# so that every run sees the same number of episodes.
PPO_SCALE=4

# One CPU thread per run: many runs share the machine.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs/MultiCluster
for seed in $SEEDS; do
  for variant in "${VARIANTS[@]}"; do
    name="$(echo "$variant" | sed 's/--[a-z-]* //g; s/ /-/g')_n${CLUSTERS}_seed${seed}"
    [[ "$name" =~ $FILTER ]] || continue
    log="logs/MultiCluster/${CLUSTER_ENV}_${name}.log"
    scale=1
    device="$GPU"
    if [[ "$variant" == *"--algorithm ppo"* ]]; then
      scale=$PPO_SCALE
      device="$PPO_GPU"
    fi
    # shellcheck disable=SC2086  # the variant holds several arguments
    CUDA_VISIBLE_DEVICES="$device" nohup "$PY" -m MultiCluster $variant \
      --cluster-env "$CLUSTER_ENV" --clusters "$CLUSTERS" --seed "$seed" \
      --iterations $((ITERATIONS / scale)) \
      --eval-interval $((EVAL_INTERVAL / scale)) \
      --checkpoint-interval $((CHECKPOINT_INTERVAL / scale)) > "$log" 2>&1 &
    echo "Started $name on ${device:+GPU }${device:-CPU} (pid $!) -> $log"
  done
done
echo
echo "Status:   ps -o pid,etime,cmd -u \$USER | grep 'MultiCluster' | grep -v grep | wc -l"
echo "Progress: grep -h last_iteration OUTPUT/MultiCluster/$CLUSTER_ENV/*/*/exp_progress.json"
