#!/bin/bash
# Launch the multi-cluster grid (every MultiClusterQ sharing mode and both
# MultiClusterPPO critics x seeds) in parallel from the repository root.
# Output: OUTPUT/MultiCluster/<cluster_env>/<run>/   Logs: logs/MultiCluster/<run>.log
# Usage:  ./run_multicluster.sh                 (whole grid)
#         ./run_multicluster.sh average         (only runs whose name matches)
#         CLUSTERS=2 SEEDS="28 29" EPISODES=8000 ./run_multicluster.sh
#         HPARAMS=OUTPUT_TUNE/best_hparams.json ./run_multicluster.sh
#                                               (tuned hyperparameters, see
#                                                MultiCluster/tune.py)
#         GPU=1 PPO_GPU=1 ./run_multicluster.sh (GPU index; empty for CPU only)
# Jobs are started with nohup, so they survive the SSH session closing.

cd "$(dirname "$0")" || exit 1
PY="$PWD/.venv/bin/python"

CLUSTER_ENV="${CLUSTER_ENV:-Combined_Reward}"
CLUSTERS="${CLUSTERS:-4}"
# Gossip (ring averaging) runs with more clusters: with 4 a ring is almost a
# full graph.
RING_CLUSTERS="${RING_CLUSTERS:-8}"
SEEDS="${SEEDS:-28 29 30 31 32}"
# Budgets in training episodes, the same for every algorithm (MultiClusterQ
# and MultiClusterPPO collect different numbers of episodes per iteration).
EPISODES="${EPISODES:-50000}"
EVAL_EVERY="${EVAL_EVERY:-2000}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4000}"
# JSON {cluster_env: {mode: hyperparameters}} from MultiCluster/tune.py;
# empty: the defaults of MultiCluster/config.py.
HPARAMS="${HPARAMS:-}"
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
# One CPU thread per run: many runs share the machine.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs/MultiCluster
for seed in $SEEDS; do
  for variant in "${VARIANTS[@]}"; do
    clusters="$CLUSTERS"
    [[ "$variant" == *"--average-topology ring"* ]] && clusters="$RING_CLUSTERS"
    name="$(echo "$variant" | sed 's/--[a-z-]* //g; s/ /-/g')${HPARAMS:+-tuned}_n${clusters}_seed${seed}"
    [[ "$name" =~ $FILTER ]] || continue
    log="logs/MultiCluster/${CLUSTER_ENV}_${name}.log"
    device="$GPU"
    [[ "$variant" == *"--algorithm ppo"* ]] && device="$PPO_GPU"
    # shellcheck disable=SC2086  # the variant holds several arguments
    CUDA_VISIBLE_DEVICES="$device" nohup "$PY" -m MultiCluster $variant \
      --cluster-env "$CLUSTER_ENV" --clusters "$clusters" --seed "$seed" \
      --episodes "$EPISODES" --eval-every-episodes "$EVAL_EVERY" \
      --checkpoint-every-episodes "$CHECKPOINT_EVERY" \
      ${HPARAMS:+--best-hparams "$HPARAMS"} > "$log" 2>&1 &
    echo "Started $name on ${device:+GPU }${device:-CPU} (pid $!) -> $log"
  done
done
echo
echo "Status:   ps -o pid,etime,cmd -u \$USER | grep 'MultiCluster' | grep -v grep | wc -l"
echo "Progress: grep -h last_iteration OUTPUT/MultiCluster/$CLUSTER_ENV/*/*/exp_progress.json"
