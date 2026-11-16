from collections import defaultdict
from pathlib import Path
import numpy as np


def read_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(line.rstrip("\n").split("\t"))
    return rows


def read_pairs(path):
    pairs = []
    for compound, _relation, disease in read_tsv(path):
        pairs.append((int(compound), int(disease)))
    return pairs


def read_ids(path):
    ids = set()
    for row in read_tsv(path):
        ids.add(int(row[0]))
    return ids


def load_task(splits_dir, fold, split):
    assert split in ("valid", "test"), split
    root = Path(splits_dir)
    fold_dir = root / f"fold{fold}"

    kind = {} 
    for entity_id, _name, entity_kind in read_tsv(root / "entities.tsv"):
        kind[int(entity_id)] = entity_kind

    # 정답
    known = set(read_pairs(root / "ctd_all.tsv"))
    if split == "valid":
        known = known - set(read_pairs(fold_dir / "test.tsv"))
    positives = defaultdict(set) # 질병 -> 정답 약물
    for compound, disease in known:
        positives[disease].add(compound)

    drugs_full = [] # full 후보 중 약물만, 번호 순
    for entity in read_ids(fold_dir / "candidates_full.txt"):
        if kind[entity] == "Compound":
            drugs_full.append(entity)
    drugs_full.sort()

    return {
        "queries": read_pairs(fold_dir / f"{split}.tsv"),
        "common": read_ids(fold_dir / "candidates_common.txt"),
        "drugs_full": drugs_full,
        "positives": positives,
    }


def reciprocal_rank(scores, true_idx, drop):
    rivals = np.logical_not(drop) 
    rivals[true_idx] = False # 본인과는 비교 안되게
    true_score = scores[true_idx]
    higher = np.sum(scores[rivals] > true_score)
    ties = np.sum(scores[rivals] == true_score)
    rank = 1.0 + higher + 0.5 * ties
    return 1.0 / rank


def evaluate(score_fn, task):
    drugs = task["drugs_full"]
    diseases = sorted(set(d for _c, d in task["queries"]))
    scores = np.asarray(score_fn(diseases, drugs), dtype=np.float64)
    assert scores.shape == (len(diseases), len(drugs)), scores.shape

    row_of = {} # 질병 번호 - 열 번호
    for i, d in enumerate(diseases):
        row_of[d] = i
    col_of = {} #약물 번호 - 행 번호
    for j, c in enumerate(drugs):
        col_of[c] = j

    in_common = np.zeros(len(drugs), dtype=bool)
    for j, c in enumerate(drugs):
        in_common[j] = c in task["common"]
    everyone = np.ones(len(drugs), dtype=bool)

    #           이름   common 쿼리만?  후보
    settings = [("e1", True,  in_common),
                ("e2", True,  everyone),
                ("e3", False, everyone)]

    metrics = {}
    rows = []
    for name, common_only, candidates in settings:
        rr_by_disease = defaultdict(list)
        for c, d in task["queries"]:
            if common_only and (c not in task["common"] or d not in task["common"]):
                continue
            other_answers = np.zeros(len(drugs), dtype=bool)
            for j, drug in enumerate(drugs):
                other_answers[j] = drug in task["positives"][d]
            # 후보 밖 / 같은 질병의 다른 정답: 순위에서 제외
            drop = np.logical_not(candidates) | other_answers
            rr = reciprocal_rank(scores[row_of[d]], col_of[c], drop)
            rr_by_disease[d].append(rr)
            rows.append((name, d, c, rr))

        all_rr = []
        disease_means = []
        for rr_list in rr_by_disease.values():
            all_rr.extend(rr_list)
            disease_means.append(np.mean(rr_list))
        if all_rr:
            metrics[f"mrr_{name}"] = float(np.mean(all_rr))
            metrics[f"mrr_{name}_macro"] = float(np.mean(disease_means))
        else:
            metrics[f"mrr_{name}"] = float("nan")
            metrics[f"mrr_{name}_macro"] = float("nan")
        metrics[f"n_{name}"] = len(all_rr)
    return metrics, rows


if __name__ == "__main__":
    none = np.zeros(4, dtype=bool)
    assert reciprocal_rank(np.array([0.9, 0.5, 0.1, 0.0]), 0, none.copy()) == 1.0
    assert reciprocal_rank(np.array([0.9, 0.5, 0.1, 0.0]), 1, none.copy()) == 0.5
    # 동점 2개(자신 제외) → 1 + 0 + 0.5*2 = 2
    assert reciprocal_rank(np.array([0.5, 0.5, 0.5, 0.1]), 0, none.copy()) == 0.5
    # 더 높은 후보가 다른 정답이면 필터로 빠짐 → 1등
    assert reciprocal_rank(np.array([0.9, 0.5, 0.1, 0.0]), 1, np.array([True, False, False, False])) == 1.0

    # 작은 가짜 과제: 약물 10,11,12(12는 common 밖), 질병 20,21
    task = {
        "queries": [(10, 20), (11, 20), (12, 21)],
        "common": {10, 11, 20, 21},
        "drugs_full": [10, 11, 12],
        "positives": {20: {10, 11}, 21: {12}},
    }
    table = {(20, 10): 0.2, (20, 11): 0.1, (20, 12): 0.9,
             (21, 10): 0.5, (21, 11): 0.5, (21, 12): 0.5}

    def fake_model(diseases, drugs):
        """table에서 점수를 찾아 [질병 x 약물] 표로 돌려주는 가짜 모델."""
        out = np.zeros((len(diseases), len(drugs)))
        for i, d in enumerate(diseases):
            for j, c in enumerate(drugs):
                out[i, j] = table[(d, c)]
        return out

    m, rows = evaluate(fake_model, task)
    assert m["n_e1"] == 2 and m["mrr_e1"] == 1.0              # 12가 후보에서 빠지고 서로 필터됨
    assert m["n_e2"] == 2 and m["mrr_e2"] == 0.5              # 12(0.9)가 둘 다 앞섬
    assert m["n_e3"] == 3 and abs(m["mrr_e3"] - 0.5) < 1e-12  # 셋 다 동점 → 2등
    assert abs(m["mrr_e3_macro"] - 0.5) < 1e-12
    print("ranking 자체 점검 OK")
