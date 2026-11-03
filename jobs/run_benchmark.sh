#!/bin/bash
# GPU 노드에서 도는 측정 job. 저장소 루트에서 이렇게 제출:
#   jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 0-01:00:00 bash jobs/run_benchmark.sh
# 결과: ~/jobs/<JOB_ID>/stdout.log, stderr.log  (사본: results/benchmark_<시각>.log)
set -eo pipefail   # tee로 넘겨도 앞 명령 실패가 job 실패로 남게
export PYTHONUNBUFFERED=1

cd "$(dirname "$0")/.."    # 저장소 루트
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hetkg

mkdir -p results
LOG="results/benchmark_$(date +%Y%m%d_%H%M%S).log"

{
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

    echo "===== 구조 점검 ====="
    python src/dataprep/check_structure.py

    echo "===== DistMult: Original / No Gene ====="
    python src/bench/benchmark_gpu.py --graph original --model distmult
    python src/bench/benchmark_gpu.py --graph nogene   --model distmult

    echo "===== R-GCN: No Gene 먼저 (작은 그래프) → Original ====="
    python src/bench/benchmark_gpu.py --graph nogene   --model rgcn --steps 20
    # Original이 메모리 부족(OOM)이면 아래 줄의 --dim 64 --num-bases 4로 다시 시도
    python src/bench/benchmark_gpu.py --graph original --model rgcn --steps 20 \
        || python src/bench/benchmark_gpu.py --graph original --model rgcn --steps 20 --dim 64 --num-bases 4
} 2>&1 | tee "$LOG"
