#!/bin/bash
# Launch the four experiments in parallel from the repository root.
# Output: OUTPUT/<job>/PPO_*   Logs: logs/<job>.log
# Usage:  ./run_all.sh                  (all four)
#         ./run_all.sh Combined_Reward  (only the listed ones)
# Jobs are started with nohup, so they survive the SSH session closing.

cd "$(dirname "$0")" || exit 1
PY="$PWD/.venv/bin/python"
JOBS=("$@")
[ ${#JOBS[@]} -eq 0 ] && JOBS=(Delayed_Reward Combined_Reward Delayed_Reward_real_data Combined_Reward_real_data)

mkdir -p logs
for j in "${JOBS[@]}"; do
  if [ ! -d "$j" ]; then echo "Directory $j not found, skipping"; continue; fi
  nohup "$PY" -m "$j" > "logs/$j.log" 2>&1 &
  echo "Started $j (pid $!) -> logs/$j.log"
done
echo
echo "Status:   ps -o pid,etime,cmd -u \$USER | grep 'python -m' | grep -v grep"
echo "Progress: cat OUTPUT/*/PPO_*/exp_progress.json"
