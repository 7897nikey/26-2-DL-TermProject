"""2 보조 (탐색적): E2에서 common 밖 약물이 정답보다 위에 오는 개수.

E1과 E2는 쿼리가 같고 후보만 다르다(E2 = E1 + common 밖 약물 ~72개).
같은 쌍에서 (E2 n_higher + 0.5 n_ties) − (E1 n_higher + 0.5 n_ties) = 정답보다 앞선 common 밖 약물 수.
common 밖 약물 = 원래 고립 14개(0 벡터) + keep에서만 연결된 약물(~58개, remove·T 풀에 없음).
결과 파일(results/eval)의 기록만 읽는다.
"""
import pandas as pd

from analysis.common import EVAL, FOLDS, SEEDS, write_tsv
import records  # noqa: E402


def main():
    rows = []
    for model in ("distmult", "rgcn", "transe"):
        for cond in ("A", "A_prime", "B", "C", "D"):
            vals, n_out = [], []
            for f in FOLDS:
                common = set(int(x) for x in open(EVAL.parents[1] / "splits" / f"fold{f}" / "candidates_common.txt"))
                for s in SEEDS:
                    p = EVAL / model / cond / f"fold{f}_seed{s}_test.tsv"
                    if not p.exists():
                        continue
                    recs = records.read_records(p)
                    e1 = {(r["disease_id"], r["drug_id"]): r for r in recs if r["setting"] == "E1"}
                    for r in recs:
                        if r["setting"] != "E2":
                            continue
                        a = e1[(r["disease_id"], r["drug_id"])]
                        vals.append((r["rank"] - a["rank"]))
                        n_out.append(r["n_rivals"] - a["n_rivals"])
            if vals:
                rows.append({"model": model, "cond": cond, "n_records": len(vals),
                             "outside_common_rivals_mean": sum(n_out) / len(n_out),
                             "outside_ranked_above_mean": sum(vals) / len(vals),
                             "share_pairs_with_>=50_above": sum(v >= 50 for v in vals) / len(vals)})
    df = pd.DataFrame(rows)
    write_tsv(df, "s2_e2_outside_common.tsv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
