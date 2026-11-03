#!/bin/bash
# 원논문 TransE 재현 job (GPU 노드). 저장소 루트에서:
#   jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 0-06:00:00 bash jobs/replicate_transe.sh nogene
#   jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 1-00:00:00 bash jobs/replicate_transe.sh full
# 학습 → 시험셋 평가 → results/replication/ 에 CSV 복사
# 시간 초과로 끊기면: 같은 명령에 두 번째 인자로 resume (가장 최근 실험을 이어서 학습)
set -e
export PYTHONUNBUFFERED=1

VARIANT="${1:?nogene 또는 full}"
MODE="${2:-start}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$ROOT/external"
NAME="hetionet-fold1-${VARIANT}-with-inverse-transe"
CONFIG="$ROOT/configs/replication/${NAME}.yaml"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate libkge
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

cd "$EXT/kge"
if [ "$MODE" = "resume" ]; then
    RUN="$(ls -d local/experiments/*-"$NAME" | tail -1)"
    echo "이어서 학습: $RUN"
    kge resume "$RUN"
else
    kge start "$CONFIG"
    RUN="$(ls -d local/experiments/*-"$NAME" | tail -1)"
fi
echo "실험 폴더: $EXT/kge/$RUN"

# 시험셋 평가 (원논문 evaluate_test.py; ./kge 기준 상대경로라서 external에서 실행)
cd "$EXT"
python kge/evaluate_test.py -p "kge/$RUN/"

mkdir -p "$ROOT/results/replication"
cp "kge/results/hetionet-fold1-${VARIANT}-with-inverse-transe.csv" "$ROOT/results/replication/"
echo "결과: results/replication/hetionet-fold1-${VARIANT}-with-inverse-transe.csv"
