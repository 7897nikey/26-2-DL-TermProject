"""analysis/ 공통 도우미. 저장소 코드(src/eval, src/train)는 읽기·호출만 한다.

저장소 루트에서 `conda run -n hetkg python -m analysis.<모듈>` 로 실행한다.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "splits"
OUT = REPO / "analysis" / "out"
RESULTS = REPO / "results"
EVAL = RESULTS / "eval"
FOLDS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)
CONDS = ("A", "A_prime", "B", "C", "D")
LABEL = {"A": "A", "A_prime": "A′", "B": "B", "C": "C", "D": "D"}
# 조건 → (학습 그래프, 샘플링, 음성 풀 변형): scripts/run_main.py CONDITIONS와 같은 값 (manifest로 대조)
COND_SPEC = {"A": ("keep", "U", "keep"), "B": ("remove", "U", "remove"), "C": ("keep", "T", "keep"),
             "D": ("remove", "T", "remove"), "A_prime": ("keep", "U", "remove")}

for p in (REPO / "src" / "eval", REPO / "src" / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=None)
def entities():
    """DataFrame id, key, type (splits/entities.tsv)."""
    return pd.read_csv(SPLITS / "entities.tsv", sep="\t", header=None, names=["id", "key", "type"])


@lru_cache(maxsize=None)
def relations():
    df = pd.read_csv(SPLITS / "relations.tsv", sep="\t", header=None, names=["id", "name"])
    return dict(zip(df["name"], df["id"]))


@lru_cache(maxsize=None)
def train_triples(fold, variant):
    """정방향 학습 트리플 [n, 3] int64 (역관계는 저장돼 있지 않다: 계획서 출력 구조)."""
    df = pd.read_csv(SPLITS / f"fold{fold}" / variant / "train.tsv", sep="\t", header=None, dtype=np.int64)
    return df.to_numpy()


@lru_cache(maxsize=None)
def disease_names():
    """{entities.tsv key: 이름} — data/raw/hetionet-v1.0-nodes.tsv."""
    raw = pd.read_csv(REPO / "data" / "raw" / "hetionet-v1.0-nodes.tsv", sep="\t")
    return dict(zip(raw["id"], raw["name"]))


def write_tsv(df, name):
    path = OUT / name
    df.to_csv(path, sep="\t", index=False, float_format="%.6g")
    return path


def spearman(x, y):
    """평균 순위(동점) 기반 Spearman ρ (scipy 없음)."""
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")
