#!/bin/bash
# RL4CC federated / gossip experiments (MultiClusterRL4CC) and the
# MultiClusterQ averaging runs they are compared with, in parallel, from the
# repository root. Every run of a seed uses the same training problems,
# initialisation and hyperparameters.
#   federated:  python -m MultiClusterRL4CC --protocol federated  (4 clusters)
#               python -m MultiCluster --sharing average --average-topology full
#   gossip:     python -m MultiClusterRL4CC --protocol gossip     (8 clusters)
#               the same with --n-models-to-share 2 --merge-strategy average
#               (each cluster and two random neighbours)
#               python -m MultiCluster --sharing average --average-topology ring
# Output: OUTPUT_RL4CC/{MultiClusterRL4CC,MultiCluster}/<cluster_env>/<run>/
#         (separate from OUTPUT/, the runs of run_multicluster.sh)
# Logs:   logs/MultiClusterRL4CC/<cluster_env>_<run>.log
# Usage:  ./run_rl4cc.sh                     (whole grid: 2 envs x 5 x seeds)
#         ./run_rl4cc.sh rl4cc-gossip        (only runs whose name matches)
#         ./run_rl4cc.sh 'm2-avg|average-ring'
#                                            (gossip average and its reference)
#         HPARAMS=OUTPUT_TUNE/best_hparams.json ./run_rl4cc.sh
#                                            (tuned: average-full for the
#                                             federated pair, average-ring
#                                             for the gossip runs)
# Then:   .venv/bin/python -m MultiClusterRL4CC.compare [--tag tuned]
# Jobs are started with nohup, so they survive the SSH session closing.

cd "$(dirname "$0")" || exit 1
PY="$PWD/.venv/bin/python"

CLUSTER_ENVS="${CLUSTER_ENVS:-Combined_Reward Delayed_Reward}"
FED_CLUSTERS="${FED_CLUSTERS:-4}"
GOSSIP_CLUSTERS="${GOSSIP_CLUSTERS:-8}"
# 10 seeds: an equivalence test needs more seeds than a difference test
# (see MultiClusterRL4CC/README.md).
SEEDS="${SEEDS:-28 29 30 31 32 33 34 35 36 37}"
EPISODES="${EPISODES:-20000}"
EVAL_EVERY="${EVAL_EVERY:-2000}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4000}"
HPARAMS="${HPARAMS:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-OUTPUT_RL4CC}"
FILTER="${1:-.}"  # regular expression on the run name
GPU="${GPU-}"     # GPU index, or empty for CPU only (default)

# name prefix | clusters | command
VARIANTS=(
  "average-full|$FED_CLUSTERS|-m MultiCluster --sharing average --average-topology full"
  "rl4cc-fed|$FED_CLUSTERS|-m MultiClusterRL4CC --protocol federated"
  "average-ring|$GOSSIP_CLUSTERS|-m MultiCluster --sharing average --average-topology ring"
  "rl4cc-gossip|$GOSSIP_CLUSTERS|-m MultiClusterRL4CC --protocol gossip"
  "rl4cc-gossip-m2-avg|$GOSSIP_CLUSTERS|-m MultiClusterRL4CC --protocol gossip --n-models-to-share 2 --merge-strategy average"
)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs/MultiClusterRL4CC
for env in $CLUSTER_ENVS; do
  for seed in $SEEDS; do
    for variant in "${VARIANTS[@]}"; do
      IFS="|" read -r prefix clusters command <<< "$variant"
      name="${prefix}${HPARAMS:+-tuned}_n${clusters}_seed${seed}"
      [[ "$name" =~ $FILTER ]] || continue
      log="logs/MultiClusterRL4CC/${env}_${name}.log"
      # shellcheck disable=SC2086  # the command holds several arguments
      CUDA_VISIBLE_DEVICES="$GPU" nohup "$PY" $command \
        --cluster-env "$env" --clusters "$clusters" --seed "$seed" \
        --episodes "$EPISODES" --eval-every-episodes "$EVAL_EVERY" \
        --checkpoint-every-episodes "$CHECKPOINT_EVERY" \
        --output-root "$OUTPUT_ROOT" \
        ${HPARAMS:+--best-hparams "$HPARAMS"} > "$log" 2>&1 &
      echo "Started $env $name (pid $!) -> $log"
    done
  done
done
echo
echo "Progress: grep -h last_iteration $OUTPUT_ROOT/*/*/*/*/exp_progress.json | sort | uniq -c"
echo "Compare:  $PY -m MultiClusterRL4CC.compare --root $OUTPUT_ROOT${HPARAMS:+ --tag tuned}"
