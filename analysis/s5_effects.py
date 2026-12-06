"""5. 효과 크기: 기존 집계 보고서 JSON(E1)의 대비를 절대값과 상대 %로.

상대 %: ΔU/A, ΔT/C, A′−A /A, B−A′ /A′ 와 /A, I는 절대값과 함께 "상대 척도 상호작용" ΔU/A − ΔT/C.
seed별 상대 %도 (seed별 조건 MRR로) 계산한다.
"""
import json

import numpy as np
import pandas as pd

from analysis.common import EVAL, OUT, spearman, write_tsv

FILES = {"DistMult": "distmult_report.json", "R-GCN": "rgcn_report.json", "TransE": "transe_prelim.json"}


def main():
    rows = []
    for model, fn in FILES.items():
        rep = json.loads((EVAL / fn).read_text(encoding="utf-8"))
        e1 = rep["settings"]["E1"]
        for agg in ("micro", "macro"):
            m = {c: v[f"mrr_{agg}"] for c, v in e1["conditions"].items()}
            con = e1[f"contrasts_{agg}"]
            def add(name, val, base_name):
                base = m[base_name]
                rows.append({"model": model, "agg": agg, "contrast": name, "abs": val, "base": base_name,
                             "base_mrr": base, "rel_pct": 100 * val / base})
            add("ΔU = B−A", con["dU"], "A")
            if "dT" in con:
                add("ΔT = D−C", con["dT"], "C")
                rows.append({"model": model, "agg": agg, "contrast": "I = ΔU−ΔT", "abs": con["I"], "base": "A",
                             "base_mrr": m["A"], "rel_pct": 100 * con["I"] / m["A"]})
                rows.append({"model": model, "agg": agg, "contrast": "I_rel = ΔU/A − ΔT/C (%p)", "abs": float("nan"),
                             "base": "-", "base_mrr": float("nan"),
                             "rel_pct": 100 * (con["dU"] / m["A"] - con["dT"] / m["C"])})
            if "Aprime_minus_A" in con:
                add("A′−A", con["Aprime_minus_A"], "A")
                add("B−A′", con["B_minus_Aprime"], "A_prime")
                rows.append({"model": model, "agg": agg, "contrast": "A′−A 몫 (/ΔU)", "abs": float("nan"),
                             "base": "ΔU", "base_mrr": con["dU"], "rel_pct": 100 * con["Aprime_minus_A"] / con["dU"]})
    df = pd.DataFrame(rows)
    write_tsv(df, "s5_effect_sizes.tsv")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))

    # seed별 상대 ΔU (micro): 보고서의 seed별 대비 / seed별 A MRR은 기록에서 다시 구한다
    import aggregate  # noqa: E402
    seed_rows = []
    for model in ("distmult", "rgcn"):
        runs, _ = aggregate.load_runs(str(EVAL), model, "test")
        oof = aggregate.out_of_fold(runs, "E1", str(EVAL.parents[1] / "splits"), "test")
        for s in (0, 1, 2):
            mm = {c: float(oof["rr_by_seed"][c][s].mean()) for c in oof["rr_by_seed"]}
            seed_rows.append({"model": model, "seed": s, **{f"mrr_{c}": v for c, v in mm.items()},
                              "dU_rel_pct": 100 * (mm["B"] - mm["A"]) / mm["A"],
                              "dT_rel_pct": 100 * (mm["D"] - mm["C"]) / mm["C"],
                              "D_minus_C": mm["D"] - mm["C"], "B_minus_Aprime": mm["B"] - mm["A_prime"]})
    sd = pd.DataFrame(seed_rows)
    write_tsv(sd, "s5_seed_relative.tsv")
    print(sd.to_string(index=False))

    # 보조: 질병 특성끼리 상관 (s4 결과)
    dis = pd.read_csv(OUT / "s4_disease_contrasts.tsv", sep="\t")
    d = dis[dis.model == "distmult"]
    print("train_ctd vs n_test_pairs Spearman:", round(spearman(d.train_ctd, d.n_test_pairs), 3))
    print("deg_keep vs gene_edges Spearman:", round(spearman(d.deg_keep, d.gene_edges), 3))
    print("n_test_pairs 분포:", d.n_test_pairs.describe().round(2).to_dict())


if __name__ == "__main__":
    main()
