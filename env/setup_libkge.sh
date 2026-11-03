#!/bin/bash
# 원논문(Ratajczak et al., 2022) TransE 재현용 환경. 로그인 노드에서 한 번만 실행:
#   bash env/setup_libkge.sh
# 하는 일: conda 환경 libkge 만들기 → LibKGE와 원논문 코드 받기 → 원논문 파일을 LibKGE에 끼워 넣기
# 원논문 데이터를 먼저 받아 두어야 함: bash env/get_data.sh
# 다시 실행해도 안전함 (이미 있는 건 건너뜀).
set -e
export PIP_NO_CACHE_DIR=1       # 서버 용량 제한: pip 캐시(torch만 1.8GB)를 남기지 않음

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$ROOT/external"            # git에 올리지 않음
KGE="$EXT/kge"
PAPER="$EXT/metafilter-experiment"
ENV_NAME=libkge

source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -n "${ENV_NAME}" python=3.9 -y
fi
conda activate "${ENV_NAME}"

mkdir -p "$EXT"
[ -d "$KGE" ]   || git clone https://github.com/uma-pi1/kge.git "$KGE"
[ -d "$PAPER" ] || git clone https://github.com/fratajcz/metafilter-experiment.git "$PAPER"
# 재현에 쓴 버전으로 고정 (2026-11-03 기준 각 저장소 최신 커밋)
git -C "$KGE" checkout -q 9bca31fefbfc41d48fdc03396acd0cf42eee9dc4
git -C "$PAPER" checkout -q d1aca45e197c82a82738054ae9ee076345aa3d9a

# 원논문 시기(2021)에 맞춘 버전. torch 2.x / 최신 ax로 가면 LibKGE import가 깨질 수 있어서 고정
cat > "$EXT/constraints.txt" <<'C'
torch==1.13.1
numpy<1.24
pandas<2
sqlalchemy<2
ax-platform<0.4
C
pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cu117
pip install -c "$EXT/constraints.txt" -e "$KGE" scikit-learn scipy

# --- 원논문 파일 끼워 넣기 (원논문 README의 설치 절차) ---
cp "$PAPER/job/MyFile.py" "$PAPER/job/MyFile.yaml" "$KGE/kge/job/"
# 원저자 서버 경로를 우리 경로로 교체
sed -i "s#/home/icb/florin.ratajczak/kge/#$KGE/#" "$KGE/kge/job/MyFile.py"
grep -q "MyFile" "$KGE/kge/job/__init__.py" || echo "from kge.job.MyFile import MyJob" >> "$KGE/kge/job/__init__.py"
cp "$PAPER/evaluator.py" "$PAPER/evaluate_test.py" "$KGE/"
cp -r "$PAPER/truth_hetionet" "$KGE/"
mkdir -p "$KGE/data" "$KGE/results"

for v in full nogene; do
    name="hetionet-fold1-${v}-with-inverse"
    src="$ROOT/data/paper/$name"
    if [ ! -f "$src/train.del" ] || [ ! -f "$src/entity_ids.del" ]; then
        echo "경고: $src 에 데이터 파일 없음. bash env/get_data.sh 로 먼저 받으세요."; continue
    fi
    ln -sfn "$src" "$KGE/data/$name"
    # LibKGE는 데이터 폴더에 dataset.yaml이 있어야 읽음. 없으면 만들어 줌
    [ -f "$src/dataset.yaml" ] || python "$ROOT/src/replication/make_dataset_yaml.py" "$src"
done

python -c "import torch, kge.job; from kge.job.MyFile import MyJob; print('torch', torch.__version__, '| LibKGE + MyJob import OK')"
echo "설치 완료. 학습은 GPU 노드에서: jobsubmit ... bash jobs/replicate_transe.sh nogene"
