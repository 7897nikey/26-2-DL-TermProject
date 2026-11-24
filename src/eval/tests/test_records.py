"""records.py 테스트. 실행 (저장소 루트에서): python -m pytest -p no:cacheprovider src/eval/tests -q
실제 데이터 테스트는 splits/가 필요하다 (python src/dataprep/make_splits.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import ranking  # noqa: E402
import records  # noqa: E402

SPLITS = EVAL.parents[1] / "splits"
FOLDS = (1, 2, 3, 4, 5)
N_DRUGS_FULL = 1552
EXPECTED_N = {  # (split, setting) -> fold 1~5 질의 수
    ("test", "E1"): (151, 149, 150, 150, 151), ("test", "E2"): (151, 149, 150, 150, 151),
    ("test", "E3"): (151,) * 5,
    ("valid", "E1"): (149, 150, 150, 151, 151), ("valid", "E2"): (149, 150, 150, 151, 151),
    ("valid", "E3"): (151,) * 5,
}
EXPECTED_COMMON = (1480, 1479, 1480, 1481, 1482)

needs_splits = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                  reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")


def meta(fold=1, split="test", seed=0):
    return {"model": "rand", "condition": "A", "fold": fold, "seed": seed, "split": split}


def random_scores(seed, ties=False):
    """호출할 때마다 같은 행렬을 주는 무작위 score_fn. ties=True면 정수 5단계라 동점이 많다."""
    def fn(diseases, drugs):
        rng = np.random.default_rng(seed)
        shape = (len(diseases), len(drugs))
        return rng.integers(0, 5, shape).astype(float) if ties else rng.standard_normal(shape)
    return fn


# ranking.py __main__의 작은 가짜 과제 (데이터 그대로)
FAKE_TASK = {
    "queries": [(10, 20), (11, 20), (12, 21)],
    "common": {10, 11, 20, 21},
    "drugs_full": [10, 11, 12],
    "positives": {20: {10, 11}, 21: {12}},
}
FAKE_TABLE = {(20, 10): 0.2, (20, 11): 0.1, (20, 12): 0.9,
              (21, 10): 0.5, (21, 11): 0.5, (21, 12): 0.5}


def fake_model(diseases, drugs):
    return np.array([[FAKE_TABLE[(d, c)] for c in drugs] for d in diseases])


# 1. 손 계산 ---------------------------------------------------------------
def test_hand_computed_fake_task():
    recs = records.rank_queries(fake_model, FAKE_TASK, meta())
    got = {(r["setting"], r["disease_id"], r["drug_id"]): (r["rank"], r["n_rivals"], r["n_higher"], r["n_ties"])
           for r in recs}
    # E1: 보기 {10,11}, 같은 질병 다른 정답은 필터 → 경쟁 후보 없음. (12,21)은 12가 common 밖이라 제외
    # E2: 보기 {10,11,12}, 경쟁 후보는 12(0.9)뿐 → 둘 다 2등
    # E3: E2 + (12,21): 경쟁 후보 10, 11이 모두 0.5로 동점 → 1 + 0.5*2 = 2
    assert got == {
        ("E1", 20, 10): (1.0, 0, 0, 0), ("E1", 20, 11): (1.0, 0, 0, 0),
        ("E2", 20, 10): (2.0, 1, 1, 0), ("E2", 20, 11): (2.0, 1, 1, 0),
        ("E3", 20, 10): (2.0, 1, 1, 0), ("E3", 20, 11): (2.0, 1, 1, 0), ("E3", 21, 12): (2.0, 2, 0, 2),
    }
    assert all(r["rr"] == 1.0 / r["rank"] for r in recs)

    m, _ = ranking.evaluate(fake_model, FAKE_TASK)
    s = records.summarize(recs)
    for st in records.SETTINGS:
        assert s[st]["n"] == m[f"n_{st.lower()}"]
        assert s[st]["mrr_micro"] == pytest.approx(m[f"mrr_{st.lower()}"], abs=1e-12)
        assert s[st]["mrr_macro"] == pytest.approx(m[f"mrr_{st.lower()}_macro"], abs=1e-12)
    assert s["E3"]["hits@1"] == 0 and s["E3"]["hits@3"] == 1 and s["E3"]["mean_rank"] == 2.0


def test_meta_and_score_checks():
    with pytest.raises(ValueError, match="meta에 없는 키"):
        records.rank_queries(fake_model, FAKE_TASK, {"model": "x"})
    with pytest.raises(ValueError, match="NaN"):
        records.rank_queries(lambda d, c: np.full((len(d), len(c)), np.nan), FAKE_TASK, meta())


# 2. 회귀 (실제 데이터) --------------------------------------------------------
@needs_splits
@pytest.mark.parametrize("ties", [False, True], ids=["continuous", "ties"])
@pytest.mark.parametrize("split", ["valid", "test"])
@pytest.mark.parametrize("fold", FOLDS)
def test_regression_vs_ranking(fold, split, ties):
    task = ranking.load_task(SPLITS, fold, split)
    fn = random_scores(1000 * fold + (split == "test"), ties)
    m, rows = ranking.evaluate(fn, task)
    recs = records.rank_queries(fn, task, meta(fold, split))
    s = records.summarize(recs)
    for st in records.SETTINGS:
        k = st.lower()
        assert s[st]["n"] == m[f"n_{k}"]
        assert abs(s[st]["mrr_micro"] - m[f"mrr_{k}"]) <= 1e-12
        assert abs(s[st]["mrr_macro"] - m[f"mrr_{k}_macro"]) <= 1e-12
    # 질의 단위로도 같다
    ref = {(name.upper(), d, c): rr for name, d, c, rr in rows}
    assert len(ref) == len(rows) == len(recs)
    assert all(ref[(r["setting"], r["disease_id"], r["drug_id"])] == r["rr"] for r in recs)


# 3. 개수 -----------------------------------------------------------------
@needs_splits
@pytest.mark.parametrize("split", ["valid", "test"])
@pytest.mark.parametrize("fold", FOLDS)
def test_counts(fold, split):
    man = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))["folds"][f"fold{fold}"]
    task = ranking.load_task(SPLITS, fold, split)
    recs = records.rank_queries(random_scores(fold), task, meta(fold, split))
    n = {st: sum(r["setting"] == st for r in recs) for st in records.SETTINGS}

    for st in records.SETTINGS:
        assert n[st] == EXPECTED_N[(split, st)][fold - 1], (st, n)
    assert n["E3"] == man[split]
    assert n["E1"] == n["E2"] == man[split] - man[f"excluded_{split}"]

    sizes = {st: int(mask.sum()) for st, _, mask in records.candidate_masks(task)}
    assert sizes["E1"] == man["common_compound"] == EXPECTED_COMMON[fold - 1]
    assert sizes["E2"] == sizes["E3"] == len(task["drugs_full"]) == N_DRUGS_FULL

    # n_rivals = 보기 수 - 1(정답) - 보기 안의 다른 정답 수
    masks = {st: mask for st, _, mask in records.candidate_masks(task)}
    for r in recs:
        others = sum(1 for c in task["positives"][r["disease_id"]]
                     if c != r["drug_id"] and c in task["drugs_full"] and masks[r["setting"]][task["drugs_full"].index(c)])
        assert r["n_rivals"] == sizes[r["setting"]] - 1 - others
        assert r["n_higher"] + r["n_ties"] <= r["n_rivals"]


# 4. 누수 -----------------------------------------------------------------
@needs_splits
@pytest.mark.parametrize("fold", FOLDS)
def test_valid_filter_never_sees_test(fold):
    fd = SPLITS / f"fold{fold}"
    test_pairs = set(ranking.read_pairs(fd / "test.tsv"))
    valid_pairs = set(ranking.read_pairs(fd / "valid.tsv"))
    all_pairs = set(ranking.read_pairs(SPLITS / "ctd_all.tsv"))
    used = lambda task: {(c, d) for d, cs in task["positives"].items() for c in cs}  # noqa: E731

    v = used(ranking.load_task(SPLITS, fold, "valid"))
    assert not (v & (test_pairs - valid_pairs))
    assert v == all_pairs - test_pairs  # 학습 + 검증 CtD
    assert used(ranking.load_task(SPLITS, fold, "test")) == all_pairs


# 5. 이론값 ---------------------------------------------------------------
@needs_splits
@pytest.mark.parametrize("split", ["valid", "test"])
def test_theoretical_values(split):
    task = ranking.load_task(SPLITS, 1, split)

    def oracle(diseases, drugs):
        out = np.random.default_rng(0).uniform(0, 1, (len(diseases), len(drugs)))
        for i, d in enumerate(diseases):
            for j, c in enumerate(drugs):
                if c in task["positives"].get(d, ()):
                    out[i, j] = 1e6
        return out

    recs = records.rank_queries(oracle, task, meta(1, split))
    assert all(r["rank"] == 1.0 and r["n_higher"] == 0 for r in recs)
    assert all(v["mrr_micro"] == 1.0 and v["mrr_macro"] == 1.0 for v in records.summarize(recs).values())

    recs = records.rank_queries(lambda d, c: np.zeros((len(d), len(c))), task, meta(1, split))
    assert all(r["rank"] == 1 + 0.5 * r["n_rivals"] and r["n_ties"] == r["n_rivals"] and r["n_higher"] == 0
               for r in recs)


# 6. 결정성 / 왕복 ----------------------------------------------------------
def _determinism(task, fn, tmp_path):
    recs = records.rank_queries(fn, task, meta())
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    records.write_records(a, recs)
    records.write_records(b, list(reversed(recs)))  # 입력 순서가 달라도 같은 파일
    assert a.read_bytes() == b.read_bytes()
    assert b"\r" not in a.read_bytes()
    back = records.read_records(a)
    assert back == sorted(recs, key=lambda r: (r["setting"], r["disease_id"], r["drug_id"]))
    assert list(back[0]) == list(records.FIELDS)


def test_determinism_fake(tmp_path):
    _determinism(FAKE_TASK, fake_model, tmp_path)


@needs_splits
def test_determinism_real(tmp_path):
    _determinism(ranking.load_task(SPLITS, 2, "test"), random_scores(7), tmp_path)


# 7. summarize 가드 ---------------------------------------------------------
def test_summarize_rejects_mixed_runs():
    recs = records.rank_queries(fake_model, FAKE_TASK, meta(seed=0))
    for key, val in (("model", "other"), ("condition", "B"), ("seed", 1), ("split", "valid")):
        other = [{**r, key: val} for r in recs]
        with pytest.raises(ValueError, match="섞여"):
            records.summarize(recs + other)


def test_summarize_allows_mixed_folds():
    a = records.rank_queries(fake_model, FAKE_TASK, meta(fold=1))
    b = records.rank_queries(fake_model, FAKE_TASK, meta(fold=2))
    s = records.summarize(a + b)
    assert s["E3"]["n"] == 6 and s["E3"]["mrr_micro"] == pytest.approx(0.5)
