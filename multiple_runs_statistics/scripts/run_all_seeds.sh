#!/usr/bin/env bash
# Train + eval every seed in config/seeds.txt for A1 and/or MAJ.
# Does not modify existing project files; outputs go under runs/ and data/raw/.
#
# Usage:
#   ./scripts/run_all_seeds.sh              # both methods
#   ./scripts/run_all_seeds.sh A1           # A1 only
#   ./scripts/run_all_seeds.sh MAJ
#   MAX_ITERS=2000 ./scripts/run_all_seeds.sh A1   # short smoke train
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
METHOD_FILTER="${1:-ALL}"
SEEDS_FILE="$ROOT/config/seeds.txt"

SEEDS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  case "$line" in
    ''|\#*) continue ;;
  esac
  SEEDS+=("$line")
done < "$SEEDS_FILE"

if [[ ${#SEEDS[@]} -eq 0 ]]; then
  echo "No seeds in $SEEDS_FILE" >&2
  exit 1
fi

if [[ "$METHOD_FILTER" == "ALL" ]]; then
  METHODS=(A1 MAJ)
else
  METHODS=("$METHOD_FILTER")
fi

echo "methods=${METHODS[*]} seeds=${SEEDS[*]}"
echo "NOTE: run this with the Python env that can import each project's deps (torch/ray/RL4CC)."

for method in "${METHODS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "======== TRAIN $method seed=$seed ========"
    python "$ROOT/scripts/train_seed.py" --method "$method" --seed "$seed"
    echo "======== EVAL  $method seed=$seed ========"
    python "$ROOT/scripts/eval_seed.py" --method "$method" --seed "$seed"
  done
done

echo "All requested seeds finished. Next:"
echo "  source $ROOT/.venv/bin/activate"
echo "  python $ROOT/scripts/collect_seed_metrics.py"
echo "  python $ROOT/scripts/run_seed_level_tests.py"
