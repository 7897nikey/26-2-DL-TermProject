#!/bin/bash
# 로그인 노드에서 한 번만 실행: conda 환경 만들기 (매뉴얼상 환경 세팅은 로그인 노드에서 허용)
#   bash env/setup_env.sh
# GPU 확인은 로그인 노드가 아니라 jobsubmit으로 띄운 GPU 노드에서 한다 (jobs/run_benchmark.sh).
# 서버 장애 등으로 환경이 깨졌으면 먼저 rm -rf ~/.conda/envs/hetkg 후 다시 실행.
set -e

ENV_NAME=hetkg

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "환경 ${ENV_NAME}이 이미 있음. 패키지만 확인"
else
    conda create -n "${ENV_NAME}" python=3.10 -y
fi
conda activate "${ENV_NAME}"

# PyTorch (CUDA 12.1 빌드). A5000, RTX 4000 Ada 모두 지원
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# PyG: R-GCN(RGCNConv)은 추가 확장(torch-scatter 등) 없이도 동작
pip install torch_geometric==2.6.1 numpy pandas

python -c "import torch, torch_geometric; print('torch', torch.__version__, '| pyg', torch_geometric.__version__)"
echo "설치 완료. 로그인 노드에는 GPU가 없으므로 cuda=False가 정상"
