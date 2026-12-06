# 계획서 6절 관계별 통계 중 relation_stats.tsv에 빠진 두 항목을 따로 계산한다.
#   1) keep과 remove 후보의 교집합 크기   2) 학습 양성과의 음성 충돌률
# splits/relation_stats.tsv는 manifest에 해시가 있어 고치면 기존 결과 전부의 manifest sha가 깨지므로 건드리지 않는다.
# 실행: python src/dataprep/relation_stats_extra.py  → results/relation_stats_extra.tsv
#
# 충돌률 정의 (학습 sampler와 같은 풀·같은 역관계 포함 학습 그래프 기준):
#   양성 (h, r, t)의 tail 자리에 풀 P에서 균등하게 하나를 뽑았을 때 (h, r, t')가 다른 학습 양성일 확률.
#   자기 자신(t' = t)은 세지 않는다. 관계·자리별로 학습 양성 전체에 대해 평균한다. head 자리도 같은 방식.
#   알려진 학습 양성과의 충돌만 센다. 실제 false negative 비율이 아니다 (계획서 6절).
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "train"))
from dataset import load_dataset  # noqa: E402

DATA_DIR = ROOT / "splits"
OUT = ROOT / "results" / "relation_stats_extra.tsv"
N_DRAW = {"head": 3, "tail": 110}  # negative_sampling.py 기본값
CONDITIONS = {  # scripts/run_main.py와 같음: (학습 그래프, 샘플링, 음성 풀 variant)
    "A": ("keep", "U", "keep"), "A_prime": ("keep", "U", "remove"), "B": ("remove", "U", "remove"),
    "C": ("keep", "T", "keep"), "D": ("remove", "T", "remove"),
}


def pools(fold, sampling, pool_variant, e2t):
    """{유형 또는 None: 엔티티 id 배열}. U면 None 하나, T면 유형별 (sampler의 build_type_pools와 같은 분할)."""
    ids = load_dataset(DATA_DIR, fold, "keep", sampling, pool_variant)["neg_pool"].numpy()
    if sampling == "U":
        return {None: ids}
    types = np.array([e2t[int(i)] for i in ids])
    return {t: ids[types == t] for t in np.unique(types)}


def collision_rate(h, t, mask):
    """tail 자리: 같은 h의 다른 학습 tail 중 풀에 있는 수 / 풀 크기, 트리플 평균. mask[e] = e가 풀에 있는가."""
    in_pool = mask[t].astype(np.int64)
    _, g = np.unique(h, return_inverse=True)
    per_group = np.bincount(g, weights=in_pool)
    return float(np.mean(per_group[g] - in_pool) / mask.sum())


def main():
    rows = []
    for fold in range(1, 6):
        ds = load_dataset(DATA_DIR, fold, "keep", "U")
        e2t, id2rel, n_rel = ds["entity_to_type"], ds["id_to_relation"], ds["num_original_relations"]
        n_ent = ds["num_entities"]
        cand = {(v, s): pools(fold, s, v, e2t) for v in ("keep", "remove") for s in ("U", "T")}
        assert set(cand[("remove", "U")][None]) <= set(cand[("keep", "U")][None])
        train = {v: load_dataset(DATA_DIR, fold, v, "U")["train_with_inverse"].numpy() for v in ("keep", "remove")}
        for cond, (variant, sampling, pool_variant) in CONDITIONS.items():
            tr = train[variant]
            used = cand[(pool_variant, sampling)]
            for r in range(2 * n_rel):
                sub = tr[tr[:, 1] == r]
                name = id2rel[r] if r < n_rel else id2rel[r - n_rel] + "_inv"
                if len(sub) == 0:
                    continue
                for side, slot, other in (("head", 0, 2), ("tail", 2, 0)):
                    key = None if sampling == "U" else e2t[int(sub[0, slot])]  # sampler와 같이 관계의 첫 양성으로 유형 결정
                    pool = used.get(key, np.array([], dtype=np.int64))
                    keep_c = cand[("keep", sampling)].get(key, np.array([], dtype=np.int64))
                    rem_c = cand[("remove", sampling)].get(key, np.array([], dtype=np.int64))
                    mask = np.zeros(n_ent, dtype=bool)
                    mask[pool] = True
                    rate = collision_rate(sub[:, other], sub[:, slot], mask) if len(pool) else float("nan")
                    rows.append((fold, cond, name, side, len(sub), len(pool), len(keep_c), len(rem_c),
                                 len(np.intersect1d(keep_c, rem_c)), rate, rate * N_DRAW[side]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("fold\tcondition\trelation\tside\tn_pos\tpool_size\tkeep_candidates\tremove_candidates"
                "\tkeep_remove_intersection\tcollision_rate\texpected_collisions_per_triple\n")
        for row in rows:
            f.write("\t".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
    print(f"{len(rows)}줄 → {OUT}")


if __name__ == "__main__":
    main()
