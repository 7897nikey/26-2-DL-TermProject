#!/bin/bash
# jobsubmit용 실행기: bash scripts/run.sh <conda 환경> <파이썬 스크립트> [인자...]
#   예) bash scripts/run.sh hetkg scripts/run_main.py --condition A
#       bash scripts/run.sh libkge scripts/run_transe.py --condition A
set -eo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$1"
shift
date
python "$@"
date
