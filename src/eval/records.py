"""질의별 기록 엔진: 질병→약 순위를 질의 1개당 한 줄로 남기고, 그 기록으로 지표를 요약한다.

순위 규칙은 ranking.evaluate와 같다 (기준 문서: docs/data_prep_plan.md 7절).
- E1: common 쿼리 / common 보기, E2: common 쿼리 / full 보기, E3: 전체 쿼리 / full 보기
- 경쟁 후보 = 보기 집합 안 + 같은 질병의 다른 알려진 정답 아님 + 정답 자신 아님
- rank = 1 + n_higher + 0.5 * n_ties
- 필터(알려진 정답)는 load_task가 split에 맞춰 만든다 (valid는 test CtD를 보지 않음).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking import read_tsv  # noqa: E402  (ranking.py의 읽기 함수 재사용, 복사 금지)

FIELDS = ("model", "condition", "fold", "seed", "split", "setting", "disease_id", "drug_id",
          "rank", "rr", "n_rivals", "n_higher", "n_ties")
META_KEYS = ("model", "condition", "fold", "seed", "split")
SETTINGS = ("E1", "E2", "E3")
_TYPES = {"model": str, "condition": str, "fold": int, "seed": int, "split": str,
          "setting": str, "disease_id": int, "drug_id": int, "rank": float, "rr": float,
          "n_rivals": int, "n_higher": int, "n_ties": int}


def candidate_masks(task):
    """[(setting, common 쿼리만?, 보기 약물 mask)] — mask는 task["drugs_full"] 순서. ranking.evaluate와 같은 정의."""
    drugs = task["drugs_full"]
    in_common = np.array([c in task["common"] for c in drugs], dtype=bool)
    everyone = np.ones(len(drugs), dtype=bool)
    return [("E1", True, in_common), ("E2", True, everyone), ("E3", False, everyone)]


def rank_queries(score_fn, task, meta):
    """질의별 기록 목록. score_fn(diseases, drugs) -> [질병 x 약물] 점수 (ranking.evaluate와 같은 규약)."""
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"meta에 없는 키: {missing}")
    if meta["split"] not in ("valid", "test"):
        raise ValueError(f"split은 valid 또는 test: {meta['split']}")

    drugs = task["drugs_full"]
    diseases = sorted(set(d for _c, d in task["queries"]))
    scores = np.asarray(score_fn(diseases, drugs), dtype=np.float64)
    if scores.shape != (len(diseases), len(drugs)):
        raise ValueError(f"점수 행렬 모양 {scores.shape} != {(len(diseases), len(drugs))}")
    if not np.isfinite(scores).all():  # NaN은 비교가 전부 False라 순위가 조용히 1등으로 틀어진다
        raise ValueError("점수에 NaN/inf가 있다")

    row_of = {d: i for i, d in enumerate(diseases)}
    col_of = {c: j for j, c in enumerate(drugs)}
    common = task["common"]

    answers = {}  # 질병 -> 알려진 정답 약물 mask (자기 자신 포함, 아래에서 따로 뺀다)
    for d in diseases:
        known = task["positives"].get(d, set())  # .get: defaultdict에 키를 만들지 않게
        answers[d] = np.array([c in known for c in drugs], dtype=bool)

    base = {k: meta[k] for k in META_KEYS}
    records = []
    for setting, common_only, candidates in candidate_masks(task):
        for c, d in task["queries"]:
            if common_only and (c not in common or d not in common):
                continue
            j = col_of[c]
            rivals = candidates & ~answers[d]
            rivals[j] = False
            row = scores[row_of[d]]
            true_score = row[j]
            n_higher = int(np.sum(row[rivals] > true_score))
            n_ties = int(np.sum(row[rivals] == true_score))
            rank = 1.0 + n_higher + 0.5 * n_ties
            records.append({**base, "setting": setting, "disease_id": int(d), "drug_id": int(c),
                            "rank": rank, "rr": 1.0 / rank, "n_rivals": int(rivals.sum()),
                            "n_higher": n_higher, "n_ties": n_ties})
    return records


def _sort_key(r):
    return (r["setting"], r["disease_id"], r["drug_id"])


def _fmt(v):
    s = repr(v) if isinstance(v, float) else str(v)  # float repr은 읽으면 같은 값으로 돌아온다
    if "\t" in s or "\n" in s:
        raise ValueError(f"기록 값에 탭/줄바꿈이 있다: {s!r}")
    return s


def write_records(path, records):
    """헤더 있는 TSV (UTF-8, \\n). setting, disease_id, drug_id 순으로 정렬해서 쓴다 (안정 정렬)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(FIELDS) + "\n")
        for r in sorted(records, key=_sort_key):
            f.write("\t".join(_fmt(r[k]) for k in FIELDS) + "\n")


def read_records(path):
    rows = read_tsv(path)
    if not rows or tuple(rows[0]) != FIELDS:
        raise ValueError(f"{path}: 헤더가 다르다: {rows[:1]}")
    return [{k: _TYPES[k](v) for k, v in zip(FIELDS, row)} for row in rows[1:]]


def summarize(records):
    """setting별 {n, mrr_micro, mrr_macro, hits@1, hits@3, hits@10, mean_rank}.

    setting으로만 묶는다. fold는 여러 개가 섞여도 된다(out-of-fold 집계).
    (model, condition, seed, split) 조합이 2개 이상 섞이면 ValueError.
    """
    combos = {(r["model"], r["condition"], r["seed"], r["split"]) for r in records}
    if len(combos) > 1:
        raise ValueError(f"summarize에 (model, condition, seed, split)이 섞여 있다: {sorted(combos)}")
    out = {}
    for setting in SETTINGS:
        rs = [r for r in records if r["setting"] == setting]
        if not rs:
            out[setting] = {"n": 0, "mrr_micro": float("nan"), "mrr_macro": float("nan"),
                            "hits@1": float("nan"), "hits@3": float("nan"), "hits@10": float("nan"),
                            "mean_rank": float("nan")}
            continue
        rr = np.array([r["rr"] for r in rs])
        rank = np.array([r["rank"] for r in rs])
        by_disease = defaultdict(list)
        for r in rs:
            by_disease[r["disease_id"]].append(r["rr"])
        out[setting] = {
            "n": len(rs),
            "mrr_micro": float(np.mean(rr)),
            "mrr_macro": float(np.mean([np.mean(v) for v in by_disease.values()])),
            "hits@1": float(np.mean(rank <= 1)),
            "hits@3": float(np.mean(rank <= 3)),
            "hits@10": float(np.mean(rank <= 10)),
            "mean_rank": float(np.mean(rank)),
        }
    return out
