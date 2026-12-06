"""3. 학습량 교란 요인 (학습 없음).

- 학습 삼중항 수 (역관계 포함 = 정방향 × 2: dataset.add_inverse_relations), CtD(+CtD_inv) 비율
- epoch당 batch 수 = ceil(N / batch) (create_train_loader: drop_last 없음). DistMult 128, R-GCN 4096
- best_epoch, last_epoch: results/main_{model}_{조건}.tsv (D는 last_epoch NA → 아래 규칙으로 추정 표시)
- CtD 삼중항 갱신 근사 = (CtD 역관계 포함 수) × best_epoch, 최고 checkpoint까지 optimizer step = batch 수 × best_epoch
"""
import hashlib
import math

import numpy as np
import pandas as pd

from analysis.common import COND_SPEC, FOLDS, RESULTS, SPLITS, relations, train_triples, write_tsv

BATCH = {"distmult": 128, "rgcn": 4096}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def graph_rows():
    ctd = relations()["CtD"]
    rows = []
    for f in FOLDS:
        for v in ("keep", "remove"):
            tr = train_triples(f, v)
            n_fwd, n_ctd = len(tr), int((tr[:, 1] == ctd).sum())
            rows.append({"fold": f, "variant": v, "train_sha16": sha(SPLITS / f"fold{f}" / v / "train.tsv"),
                         "n_forward": n_fwd, "n_with_inverse": 2 * n_fwd, "n_ctd_with_inverse": 2 * n_ctd,
                         "ctd_share": n_ctd / n_fwd})
    return pd.DataFrame(rows)


def run_rows():
    out = []
    for model in ("distmult", "rgcn"):
        for c in COND_SPEC:
            df = pd.read_csv(RESULTS / f"main_{model}_{c}.tsv", sep="\t")
            assert len(df) == 15 and set(df["fold"]) == set(FOLDS), (model, c, len(df))
            df["model"] = model
            out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["last_epoch_recorded"] = pd.to_numeric(df["last_epoch"], errors="coerce")
    # 기록 없음(D): plan_early_stopping 규칙상 조기 종료면 last = best + 2×patience(=20), 200 상한
    df["last_epoch_est"] = df["last_epoch_recorded"].fillna(np.minimum(df["best_epoch"] + 20, 200))
    df["last_epoch_is_estimate"] = df["last_epoch_recorded"].isna()
    # 기록된 실행에서 규칙이 맞는지 확인
    rec = df.dropna(subset=["last_epoch_recorded"])
    ok = (rec["last_epoch_recorded"] == np.minimum(rec["best_epoch"] + 20, 200)).mean()
    return df, ok


def main():
    g = graph_rows()
    write_tsv(g, "s3_graph_size.tsv")
    print(g.to_string(index=False))

    runs, rule_ok = run_rows()
    print(f"last = min(best+20, 200) 규칙이 기록된 실행에서 맞는 비율: {rule_ok:.3f}")
    gi = g.set_index(["fold", "variant"])
    rows = []
    for _, r in runs.iterrows():
        v = COND_SPEC[r["condition"]][0]
        gg = gi.loc[(r["fold"], v)]
        nb = math.ceil(gg["n_with_inverse"] / BATCH[r["model"]])
        rows.append({"model": r["model"], "cond": r["condition"], "fold": r["fold"], "seed": r["seed"],
                     "variant": v, "n_with_inverse": gg["n_with_inverse"], "ctd_share": gg["ctd_share"],
                     "batches_per_epoch": nb, "best_epoch": r["best_epoch"],
                     "last_epoch": r["last_epoch_est"], "last_is_estimate": r["last_epoch_is_estimate"],
                     "ctd_updates_to_best": gg["n_ctd_with_inverse"] * r["best_epoch"],
                     "steps_to_best": nb * r["best_epoch"], "steps_total": nb * r["last_epoch_est"],
                     "test_e1": r["test_e1_mrr"]})
    per = pd.DataFrame(rows)
    write_tsv(per, "s3_runs.tsv")
    agg = per.groupby(["model", "cond"]).agg(
        n_with_inverse=("n_with_inverse", "mean"), ctd_share=("ctd_share", "mean"),
        batches_per_epoch=("batches_per_epoch", "mean"),
        best_epoch_mean=("best_epoch", "mean"), best_epoch_min=("best_epoch", "min"),
        best_epoch_max=("best_epoch", "max"), last_epoch_mean=("last_epoch", "mean"),
        last_is_estimate=("last_is_estimate", "any"), n_hit_200=("last_epoch", lambda x: int((x >= 200).sum())),
        ctd_updates_to_best=("ctd_updates_to_best", "mean"), steps_to_best=("steps_to_best", "mean"),
        steps_total=("steps_total", "mean")).reset_index()
    write_tsv(agg, "s3_summary.tsv")
    pd.set_option("display.width", 250)
    print(agg.to_string(index=False))

    # A′ vs A: 같은 그래프 파일인지, 같은 batch 수인지
    for m in ("distmult", "rgcn"):
        a = per[(per.model == m) & (per.cond == "A")].set_index(["fold", "seed"]).sort_index()
        ap = per[(per.model == m) & (per.cond == "A_prime")].set_index(["fold", "seed"]).sort_index()
        same_graph = (a["n_with_inverse"] == ap["n_with_inverse"]).all() and \
            (a["batches_per_epoch"] == ap["batches_per_epoch"]).all()
        d = (ap["best_epoch"] - a["best_epoch"])
        print(f"{m}: A′와 A 그래프·batch 수 동일={same_graph}, best_epoch 차(A′−A) 평균 {d.mean():.1f}, "
              f"범위 [{d.min()}, {d.max()}]")


if __name__ == "__main__":
    main()
