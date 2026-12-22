#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo
echo "Stats venv ready: $ROOT/.venv"
echo "Note: training/eval still use each project's own environment;"
echo "      this venv is only for collect_seed_metrics / run_seed_level_tests."
