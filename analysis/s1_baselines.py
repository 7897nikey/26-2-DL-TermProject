"""1. 학습 없는 기준선: 무작위 이론값, 인기도(deg_keep / deg_remove / ctd_train), 오라클 점검.

평가는 저장소의 run_eval.evaluate_model(→ adapter.make_score_fn → ranking.load_task → records.rank_queries)을
그대로 쓴다. 여기서는 평가 규약(adapter.py 맨 위)을 만족하는 작은 래퍼만 만든다.

  python -m analysis.s1_baselines --check     # fold 1: 오라클 + 인기도 1개 (시험)
  python -m analysis.s1_baselines             # 전체 fold
결과: analysis/out/eval_baseline/{이름}/{조건}/fold{k}_seed0_test.tsv(+meta), analysis/out/s1_*.tsv
"""
import argparse
import json

import numpy as np
import torch

from analysis.common import EVAL, FOLDS, OUT, SPLITS, entities, relations, train_triples, write_tsv
import adapter  # noqa: E402  (src/eval)
import records  # noqa: E402
import run_eval  # noqa: E402
import ranking  # noqa: E402

BASE_OUT = OUT / "eval_baseline"
N_REL = 46  # 원래 23 + 역관계 23 (adapter 규약)


class ScoreTable:
    """평가 규약 래퍼. 개체 표현 = [N, 1] 값 하나. score_with는 kind에 따라:
    - "popularity": 질의(h)와 무관하게 후보 t의 값 → 같은 행 반복
    - "oracle": 표현 = 개체 id, (질병 id, 약물 id)가 정답 집합에 있으면 1, 아니면 0
    """

    def __init__(self, values, kind="popularity", answers=None):
        self.rep = torch.as_tensor(np.asarray(values, dtype=np.float64)).reshape(-1, 1)
        self.kind = kind
        self.answers = answers or set()
        self.num_relations = N_REL
        self.training = False
        self.seen_rel = set()

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def entity_representations(self):
        return self.rep

    def score_with(self, h, rel_id, t):
        self.seen_rel.add(int(rel_id))
        if self.kind == "popularity":
            return t[:, 0].reshape(1, -1).expand(h.shape[0], -1).clone()
        hs = h[:, 0].long().tolist()
        ts = t[:, 0].long().tolist()
        out = torch.zeros(len(hs), len(ts), dtype=torch.float64)
        for i, d in enumerate(hs):
            for j, c in enumerate(ts):
                if (d, c) in self.answers:
                    out[i, j] = 1.0
        return out


def popularity(fold, variant, kind):
    n = len(entities())
    tr = train_triples(fold, variant)
    if kind == "deg":
        return np.bincount(tr[:, 0], minlength=n) + np.bincount(tr[:, 2], minlength=n)
    ctd = relations()["CtD"]
    sub = tr[tr[:, 1] == ctd]
    return np.bincount(sub[:, 0], minlength=n)  # 약물(head)의 학습 CtD 차수


BASELINES = {  # 이름 → (점수 그래프, 점수 종류, 평가 condition 인자)
    "pop_deg_keep": ("keep", "deg", "A"),
    "pop_deg_remove": ("remove", "deg", "B"),
    "pop_ctd_train": ("keep", "ctd", "A"),
}


def run_baseline(name, folds):
    variant, kind, cond = BASELINES[name]
    out = {}
    for f in folds:
        model = ScoreTable(popularity(f, variant, kind))
        out[f] = run_eval.evaluate_model(model, name, str(SPLITS), f, cond, 0, "test", str(BASE_OUT),
                                         overwrite=True, extra_meta={"analysis_baseline": [variant, kind]})
        assert model.seen_rel == {30}, model.seen_rel
    return out


def oracle_check(fold=1):
    test = ranking.read_pairs(SPLITS / f"fold{fold}" / "test.tsv")  # (약물, 질병)
    answers = {(d, c) for c, d in test}
    model = ScoreTable(np.arange(len(entities())), kind="oracle", answers=answers)
    summ = run_eval.evaluate_model(model, "oracle", str(SPLITS), fold, "A", 0, "test", str(BASE_OUT),
                                   overwrite=True)
    assert model.seen_rel == {30}, model.seen_rel
    return summ


def random_theory():
    """distmult/A의 E1 행 n_rivals로 균등 무작위 순위의 기대 RR = H_N/N, Hits@10 = min(10,N)/N."""
    rows = []
    for f in FOLDS:
        for r in records.read_records(EVAL / "distmult" / "A" / f"fold{f}_seed0_test.tsv"):
            if r["setting"] == "E1":
                rows.append(r)
    # n_rivals가 seed와 무관한지 확인 (후보·필터만으로 정해짐)
    for f in FOLDS:
        a = {(r["disease_id"], r["drug_id"]): r["n_rivals"]
             for r in records.read_records(EVAL / "distmult" / "A" / f"fold{f}_seed1_test.tsv") if r["setting"] == "E1"}
        b = {(r["disease_id"], r["drug_id"]): r["n_rivals"] for r in rows if (r["disease_id"], r["drug_id"]) in a}
        assert a == b, f"fold {f}: n_rivals가 seed마다 다르다"
    N = np.array([r["n_rivals"] + 1 for r in rows], dtype=np.int64)
    H = np.array([np.sum(1.0 / np.arange(1, n + 1)) for n in N])
    err = H / N
    hit10 = np.minimum(10, N) / N
    d = np.array([r["disease_id"] for r in rows])
    macro = float(np.mean([err[d == x].mean() for x in np.unique(d)]))
    return {"n_pairs": len(rows), "n_diseases": len(np.unique(d)), "N_min": int(N.min()), "N_max": int(N.max()),
            "mrr_micro": float(err.mean()), "mrr_macro": macro, "hits@10": float(hit10.mean())}


def pooled_summary(name, cond):
    recs = []
    for f in FOLDS:
        recs += records.read_records(BASE_OUT / name / cond / f"fold{f}_seed0_test.tsv")
    return records.summarize(recs)


def model_rows():
    """기존 집계 보고서 JSON의 E1 point 지표 (seed 평균, aggregate.point_metrics 값)."""
    out = []
    for model, fname in (("DistMult", "distmult_report.json"), ("R-GCN", "rgcn_report.json"),
                         ("TransE", "transe_prelim.json")):
        rep = json.loads((EVAL / fname).read_text(encoding="utf-8"))
        pm = find_point(rep)
        for c in ("A", "B"):
            m = pm[c]
            out.append({"기준": f"{model} {c}", "E1_micro": m["mrr_micro"], "E1_macro": m["mrr_macro"],
                        "E1_hits@10": m["hits@10"]})
    return out


def find_point(rep):
    """보고서 JSON에서 E1 조건별 point 지표 dict를 찾는다."""
    return rep["settings"]["E1"]["conditions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fold 1만 (오라클 + deg_keep)")
    args = ap.parse_args()

    orc = oracle_check(1)
    print("오라클 fold 1:", {k: orc[k]["mrr_micro"] for k in orc}, "n:", {k: orc[k]["n"] for k in orc})
    assert orc["E1"]["mrr_micro"] == 1.0 and orc["E1"]["hits@10"] == 1.0

    if args.check:
        s = run_baseline("pop_deg_keep", [1])
        print("deg_keep fold 1 E1:", s[1]["E1"])
        return

    rt = random_theory()
    print("무작위 이론값:", rt)
    rows = [{"기준": "무작위 (이론값)", "E1_micro": rt["mrr_micro"], "E1_macro": rt["mrr_macro"],
             "E1_hits@10": rt["hits@10"]}]
    fold_rows = []
    for name, (_v, _k, cond) in BASELINES.items():
        per_fold = run_baseline(name, FOLDS)
        for f, s in per_fold.items():
            fold_rows.append({"기준": name, "fold": f, **{f"E1_{k}": v for k, v in s["E1"].items()}})
        s = pooled_summary(name, cond)
        rows.append({"기준": name, "E1_micro": s["E1"]["mrr_micro"], "E1_macro": s["E1"]["mrr_macro"],
                     "E1_hits@10": s["E1"]["hits@10"], "n": s["E1"]["n"]})
        print(name, s["E1"])
    rows += model_rows()
    import pandas as pd
    write_tsv(pd.DataFrame(rows), "s1_baselines.tsv")
    write_tsv(pd.DataFrame(fold_rows), "s1_baselines_by_fold.tsv")
    (OUT / "s1_random_theory.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")
    write_tsv(pd.DataFrame([{"fold": 1, **{f"{k}_mrr_micro": orc[k]["mrr_micro"] for k in orc},
                             **{f"{k}_n": orc[k]["n"] for k in orc}}]), "s1_oracle_check.tsv")


if __name__ == "__main__":
    main()
