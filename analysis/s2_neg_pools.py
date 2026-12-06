"""2. 음성 풀 구성 (학습 없음).

src/train/dataset.load_dataset은 train.tsv를 읽을 때 splits/ 아래에 .pt 캐시를 쓰므로(부작용) 부르지 않는다.
대신 load_dataset이 쓰는 같은 함수(load_entities, load_negative_pool)와 같은 경로 규칙,
negative_sampling.build_type_pools를 그대로 쓴다. 경로 규칙은 manifest의 conditions와 대조한다.

학습 코드의 샘플링(negative_sampling.sample_negative_batch, trainer.train_one_epoch):
- 학습 트리플 = train_with_inverse (정방향 + 역방향, 관계 id + 23)
- 트리플마다 head 3개 / tail 110개를 풀에서 복원 균등추출 (torch.randint), 필터링 없음
- U: head·tail 모두 같은 풀 / T: build_type_pools 결과에서 그 관계의 head 유형·tail 유형 풀
"""
import json

import numpy as np
import pandas as pd

from analysis.common import COND_SPEC, FOLDS, SPLITS, relations, train_triples, write_tsv
from dataset import load_entities, load_negative_pool  # noqa: E402 (src/train)
from negative_sampling import build_type_pools  # noqa: E402

MAIN_TYPES = ("Compound", "Disease", "Gene")
N_HEAD, N_TAIL = 3, 110


def pool_path(fold, cond):
    variant, st, pool_variant = COND_SPEC[cond]
    return SPLITS / f"fold{fold}" / pool_variant / f"neg_pool_{st}.txt"


def check_manifest():
    man = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))["conditions"]
    for c, (variant, st, pv) in COND_SPEC.items():
        assert man[c]["train"] == f"{variant}/train.tsv", (c, man[c])
        assert man[c]["negative_pool"] == f"{pv}/neg_pool_{st}.txt", (c, man[c])
    return man


def type_counts(pool, e2t):
    s = pd.Series([e2t[int(i)] for i in pool]).value_counts()
    return s


def main():
    check_manifest()
    _, e2t, _ = load_entities(SPLITS / "entities.tsv")
    ctd = relations()["CtD"]

    comp_rows, exp_rows, diff_rows, coll_rows = [], [], [], []
    for f in FOLDS:
        keep_U = set(load_negative_pool(pool_path(f, "A")).tolist())
        rem_U = set(load_negative_pool(pool_path(f, "B")).tolist())
        common = set(int(x) for x in open(SPLITS / f"fold{f}" / "candidates_common.txt"))
        for c in ("A", "A_prime", "B", "C", "D"):
            pool = load_negative_pool(pool_path(f, c))
            st = COND_SPEC[c][1]
            tc = type_counts(pool.tolist(), e2t)
            n = len(pool)
            row = {"fold": f, "cond": c, "sampling": st, "pool_size": n}
            for t, k in tc.items():
                row[f"n_{t}"] = int(k)
            comp_rows.append(row)

            # CtD 트리플 하나가 받는 음성의 기대 유형 구성 (정방향·역방향 각각, 자리별)
            # 정방향 (c, CtD, d): head 3 = 약물 자리, tail 110 = 질병 자리
            # 역방향 (d, CtD_inv, c): head 3 = 질병 자리, tail 110 = 약물 자리 (평가 점수 관계)
            slots = [("CtD", "head(약물 자리)", N_HEAD, "Compound"), ("CtD", "tail(질병 자리)", N_TAIL, "Disease"),
                     ("CtD_inv", "head(질병 자리)", N_HEAD, "Disease"), ("CtD_inv", "tail(약물 자리)", N_TAIL, "Compound")]
            if st == "T":
                tp = build_type_pools(pool, e2t)
                assert set(tp["Compound"].tolist()) == {i for i in common if e2t[i] == "Compound"}
                assert set(tp["Disease"].tolist()) == {i for i in common if e2t[i] == "Disease"}
            for rel, slot, k, own_type in slots:
                if st == "U":
                    for t in tc.index:
                        exp_rows.append({"fold": f, "cond": c, "relation": rel, "slot": slot, "type": t,
                                         "expected": k * tc[t] / n})
                else:
                    exp_rows.append({"fold": f, "cond": c, "relation": rel, "slot": slot, "type": own_type,
                                     "expected": float(k)})

            # 학습 양성과의 충돌: CtD_inv tail(약물 대체) 110개 중 그 질병의 알려진 학습 CtD 약물이 뽑힐 기대 비율
            variant = COND_SPEC[c][0]
            tr = train_triples(f, variant)
            sub = tr[tr[:, 1] == ctd]
            per_dis = pd.Series(sub[:, 0]).groupby(sub[:, 2]).nunique()
            # 트리플마다 (그 질병의 학습 CtD 약물 중 풀에 있는 수 - 자기 자신 1) / 약물 자리 후보 풀 크기
            ndrug_pool = len(tp["Compound"]) if st == "T" else n
            pool_set = set(pool.tolist())
            rates = []
            for d, k in per_dis.items():
                drugs_d = set(sub[sub[:, 2] == d][:, 0].tolist())
                inpool = len(drugs_d & pool_set)
                # 이 질병의 트리플 k개 각각: 자기 자신 제외 (inpool-1)개가 충돌 후보
                rates += [(inpool - 1) / ndrug_pool] * k
            coll_rows.append({"fold": f, "cond": c, "ctd_inv_drug_slot_collision_rate": float(np.mean(rates)),
                              "expected_collisions_per_triple": float(np.mean(rates)) * N_TAIL})

        # A → A′: 빠지는 노드 유형
        gone = keep_U - rem_U
        assert rem_U <= keep_U
        tc = type_counts(gone, e2t)
        for t, k in tc.items():
            diff_rows.append({"fold": f, "type": t, "removed_from_pool": int(k)})

    comp = pd.DataFrame(comp_rows).fillna(0)
    type_cols = sorted(c for c in comp.columns if c.startswith("n_"))
    for c in type_cols:
        comp[c] = comp[c].astype(int)
        comp["frac_" + c[2:]] = comp[c] / comp["pool_size"]
    write_tsv(comp, "s2_pool_composition.tsv")
    exp = pd.DataFrame(exp_rows)
    write_tsv(exp, "s2_expected_negatives_ctd.tsv")
    write_tsv(pd.DataFrame(diff_rows), "s2_A_to_Aprime_removed.tsv")
    write_tsv(pd.DataFrame(coll_rows), "s2_collision.tsv")

    # 출력 요약
    pd.set_option("display.width", 250)
    print(comp[["fold", "cond", "pool_size"] + type_cols].to_string(index=False))
    e = exp.groupby(["cond", "relation", "slot", "type"])["expected"].agg(["mean", "min", "max"]).reset_index()
    print(e.to_string(index=False))
    print(pd.DataFrame(diff_rows).pivot(index="type", columns="fold", values="removed_from_pool").to_string())
    print(pd.DataFrame(coll_rows).to_string(index=False))


if __name__ == "__main__":
    main()
