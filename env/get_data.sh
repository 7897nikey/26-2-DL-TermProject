#!/bin/bash
# 데이터 받기 (로그인 노드에서 가능, git에는 안 올라감). 저장소 어디서든:
#   bash env/get_data.sh
# 원논문 데이터는 Zenodo가 느리고 자주 끊긴다(1.2GB, 1~2시간). 창이 닫혀도 계속 받으려면:
#   nohup bash env/get_data.sh > get_data.log 2>&1 &
set -e
cd "$(dirname "$0")/.."

# 끊기면 받던 지점부터 다시 받는다
fetch() { until curl -sS -L -C - -o "$1" "$2"; do echo "끊김, 10초 후 이어받기: $1"; sleep 10; done; }

mkdir -p data/raw
# 이미 다 받은 파일에 이어받기를 걸면 curl이 오류를 내므로 있으면 건너뜀
for f in hetionet-v1.0-edges.sif.gz hetionet-v1.0-nodes.tsv; do
    [ -s "data/raw/$f" ] || fetch "data/raw/$f" "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/$f"
done

# 원논문(Ratajczak et al. 2022) 데이터, Zenodo 5638999, CC BY 4.0 — fold 1의 Original/No Gene만 푼다
mkdir -p data/paper
if [ ! -f data/paper/hetionet-fold1-nogene-with-inverse/train.del ]; then
    fetch data/paper/data.tar.gz "https://zenodo.org/api/records/5638999/files/data.tar.gz/content"
    gzip -t data/paper/data.tar.gz
    tar -xzf data/paper/data.tar.gz -C data/paper --strip-components=1 \
        data/hetionet-fold1-full-with-inverse data/hetionet-fold1-nogene-with-inverse
    rm data/paper/data.tar.gz
fi
ls data/raw data/paper
echo 완료
