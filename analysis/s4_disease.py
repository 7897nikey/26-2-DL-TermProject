"""4. 질병별 분석 (탐색적, 학습 없음).

- 쌍별 seed 평균 RR은 aggregate.load_runs + aggregate.out_of_fold(E1)를 그대로 쓴다 (보고서와 같은 값).
- 질병별 MRR = 그 질병 쌍들의 seed 평균 RR의 평균. 대비 ΔU, A′−A, B−A′, ΔT.
- 특성 (keep 학습 그래프, 질병의 test 쌍이 있는 fold들에서 test 쌍 수로 가중 평균):
  deg_keep(전체 차수), gene_edges(Gene과 잇는 간선 수), train_ctd(학습 CtD 수), n_test_pairs(E1 쌍 수 합).
  참고용 rr_A(조건 A의 질병 MRR: 천장·평균회귀 점검).
- Spearman ρ + 질병 bootstrap 95% 백분위 구간 (10,000회, numpy default_rng(0)). 다중 비교, 탐색적.
"""
import numpy as np
import pandas as pd

from analysis.common import EVAL, FOLDS, SPLITS, disease_names, entities, relations, train_triples, write_tsv
import aggregate  # noqa: E402

N_BOOT = 10000
FEATURES = ("deg_keep", "gene_edges", "train_ctd", "n_test_pairs", "rr_A")
CONTRASTS = {"dU": ("B", "A"), "Aprime_minus_A": ("A_prime", "A"), "B_minus_Aprime": ("B", "A_prime"),
             "dT": ("D", "C")}


def rankdata(a):
    """scipy.stats.rankdata(method='average')와 같은 계산 (마지막 축)."""
    a = np.asarray(a)
    sorter = np.argsort(a, axis=-1, kind="mergesort")
    out = np.empty(a.shape, dtype=float)
    for idx in np.ndindex(a.shape[:-1]):
        s = sorter[idx]
        inv = np.empty_like(s)
        inv[s] = np.arange(len(s))
        v = a[idx][s]
        obs = np.r_[True, v[1:] != v[:-1]]
        dense = np.cumsum(obs)[inv]
        cnt = np.r_[np.nonzero(obs)[0], len(obs)]
        out[idx] = 0.5 * (cnt[dense] + cnt[dense - 1] + 1)
    return out


def spearman_rows(x, y):
    """x, y: [..., n] → ρ [...]"""
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean(-1, keepdims=True)
    ry = ry - ry.mean(-1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / den


def disease_table(model):
    runs, warnings = aggregate.load_runs(str(EVAL), model, "test")
    oof = aggregate.out_of_fold(runs, "E1", str(SPLITS), "test")
    pairs = oof["pairs"]  # (disease, drug)
    df = pd.DataFrame(pairs, columns=["disease", "drug"])
    for c, rr in oof["rr"].items():
        df[c] = rr
    # 보고서 값과 대조
    pm = aggregate.point_metrics(oof)
    return df, pm, warnings


def features(pairs_df):
    ent = entities()
    etype = ent["type"].to_numpy()
    ctd = relations()["CtD"]
    # 쌍이 어느 fold의 test인지
    fold_of = {}
    for f in FOLDS:
        for line in open(SPLITS / f"fold{f}" / "test.tsv"):
            c, _r, d = map(int, line.split("\t"))
            fold_of[(d, c)] = f
    pairs_df = pairs_df.assign(fold=[fold_of[(d, c)] for d, c in zip(pairs_df.disease, pairs_df.drug)])
    per_fold = {}
    for f in FOLDS:
        tr = train_triples(f, "keep")
        n = len(ent)
        deg = np.bincount(tr[:, 0], minlength=n) + np.bincount(tr[:, 2], minlength=n)
        g_h = etype[tr[:, 0]] == "Gene"
        g_t = etype[tr[:, 2]] == "Gene"
        gene = np.bincount(tr[g_t, 0], minlength=n) + np.bincount(tr[g_h, 2], minlength=n)
        sub = tr[tr[:, 1] == ctd]
        tctd = np.bincount(sub[:, 2], minlength=n)
        per_fold[f] = (deg, gene, tctd)
    rows = []
    for d, g in pairs_df.groupby("disease"):
        w = g["fold"].value_counts()
        tot = w.sum()
        rows.append({"disease": d,
                     "deg_keep": sum(per_fold[f][0][d] * k for f, k in w.items()) / tot,
                     "gene_edges": sum(per_fold[f][1][d] * k for f, k in w.items()) / tot,
                     "train_ctd": sum(per_fold[f][2][d] * k for f, k in w.items()) / tot,
                     "n_test_pairs": int(tot), "folds": ",".join(map(str, sorted(w.index)))})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(0)
    names = disease_names()
    ent = entities().set_index("id")
    all_dis, all_corr, all_ext = [], [], []
    boot_idx = None
    for model in ("distmult", "rgcn"):
        df, pm, warnings = disease_table(model)
        conds = ["A", "A_prime", "B", "C", "D"]
        per = df.groupby("disease")[conds].mean()
        per.columns = [f"rr_{c}" for c in conds]
        for k, (a, b) in CONTRASTS.items():
            per[k] = per[f"rr_{a}"] - per[f"rr_{b}"]
        feat = features(df).set_index("disease")
        per = per.join(feat)
        per["name"] = [names.get(ent.loc[d, "key"], "") for d in per.index]
        per["doid"] = [ent.loc[d, "key"] for d in per.index]
        per.insert(0, "model", model)
        assert len(per) == 77, len(per)
        # 대조: 질병 평균의 평균 = 보고서 macro
        for c in conds:
            assert abs(per[f"rr_{c}"].mean() - pm[c]["mrr_macro"]) < 1e-12
        all_dis.append(per.reset_index())

        n = len(per)
        if boot_idx is None:
            boot_idx = rng.integers(0, n, size=(N_BOOT, n))  # 두 모델·모든 특성에 같은 재표집 (질병 순서 같음)
            dis_order = list(per.index)
        assert list(per.index) == dis_order
        for feat_name in FEATURES:
            x = per[feat_name].to_numpy(float)
            for k in CONTRASTS:
                y = per[k].to_numpy(float)
                rho = float(spearman_rows(x, y))
                bs = spearman_rows(x[boot_idx], y[boot_idx])
                bs = bs[np.isfinite(bs)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                all_corr.append({"model": model, "feature": feat_name, "contrast": k, "rho": rho,
                                 "ci_lo": lo, "ci_hi": hi, "n_boot_valid": len(bs),
                                 "ci_excludes_0": bool(lo > 0 or hi < 0)})
        top = per.sort_values("dU", ascending=False)
        for tag, sub in (("ΔU 상위", top.head(5)), ("ΔU 하위", top.tail(5).iloc[::-1])):
            for d, r in sub.iterrows():
                all_ext.append({"model": model, "group": tag, "disease": d, "doid": r["doid"], "name": r["name"],
                                "dU": r["dU"], "Aprime_minus_A": r["Aprime_minus_A"], "rr_A": r["rr_A"],
                                "rr_B": r["rr_B"], "deg_keep": r["deg_keep"], "gene_edges": r["gene_edges"],
                                "train_ctd": r["train_ctd"], "n_test_pairs": r["n_test_pairs"]})
        if warnings:
            print(model, "집계 경고:", warnings)

    dis = pd.concat(all_dis, ignore_index=True)
    write_tsv(dis, "s4_disease_contrasts.tsv")
    corr = pd.DataFrame(all_corr)
    write_tsv(corr, "s4_spearman.tsv")
    ext = pd.DataFrame(all_ext)
    write_tsv(ext, "s4_dU_extremes.tsv")
    pd.set_option("display.width", 250)
    print(corr.to_string(index=False))
    print(ext.to_string(index=False))
    # 질병 간 ΔU 일치도 (DistMult vs R-GCN)
    a = dis[dis.model == "distmult"].set_index("disease")
    b = dis[dis.model == "rgcn"].set_index("disease")
    for k in CONTRASTS:
        print(f"DistMult vs R-GCN 질병별 {k} Spearman: {float(spearman_rows(a[k].to_numpy(), b.loc[a.index, k].to_numpy())):.3f}")
    for m in ("distmult", "rgcn"):
        s = dis[dis.model == m]
        print(m, "ΔU>0 질병 비율:", round((s.dU > 0).mean(), 3), "A′−A>0:", round((s.Aprime_minus_A > 0).mean(), 3),
              "B−A′>0:", round((s.B_minus_Aprime > 0).mean(), 3), "ΔT>0:", round((s.dT > 0).mean(), 3))


if __name__ == "__main__":
    main()
