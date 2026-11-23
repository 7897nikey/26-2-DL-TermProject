"""adapter.py 테스트. 실행 (저장소 루트에서): python -m pytest -p no:cacheprovider src/eval/tests -q
torch가 필요한 테스트는 torch가 없으면 skip, 실제 데이터 테스트는 splits/가 없으면 skip.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(1, str(EVAL.parent / "train"))
import adapter  # noqa: E402
import ranking  # noqa: E402
import records  # noqa: E402

SPLITS = EVAL.parents[1] / "splits"
FOLDS = (1, 2, 3, 4, 5)
N_ENTITIES = 47031

needs_splits = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                  reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")
needs_torch = pytest.mark.skipif(adapter.torch is None, reason="torch 없음")


def dummy(num_relations=46, seed=0, dim=32):
    import torch
    from dummy_model import DummyModel
    torch.manual_seed(seed)
    return DummyModel(num_entities=N_ENTITIES, num_relations=num_relations, embedding_dim=dim)


def meta(condition, fold=1, split="test"):
    return {"model": "dummy", "condition": condition, "fold": fold, "seed": 0, "split": split}


# 관계 번호 -----------------------------------------------------------------
@needs_splits
def test_relation_ids():
    assert adapter.relation_ids(SPLITS) == {"CtD": 7, "n_original": 23, "CtD_inv": 30}


# 1. 손 계산 ---------------------------------------------------------------
@needs_torch
def test_hand_computed_scores():
    import torch
    from dummy_model import DummyModel
    m = DummyModel(num_entities=4, num_relations=2, embedding_dim=3)
    E = [[1., 2., 0.], [0., 1., -1.], [2., 0., 1.], [-1., 1., 3.]]
    R = [[1., 0.5, 2.], [3., -1., 1.]]
    with torch.no_grad():
        m.entity_embedding.weight.copy_(torch.tensor(E))
        m.relation_embedding.weight.copy_(torch.tensor(R))
    w = adapter.EmbeddingDistMult(m)
    assert w.num_relations == 2
    diseases, drugs = [0, 3], [1, 2, 3]
    rep = w.entity_representations().detach().clone()

    def formula(a, r, b):
        return sum(E[a][k] * R[r][k] * E[b][k] for k in range(3))

    inv = adapter.score_matrix(w, rep, diseases, drugs, "inverse", 1)
    fwd = adapter.score_matrix(w, rep, diseases, drugs, "forward", 0)
    assert inv.dtype == fwd.dtype == np.float64
    np.testing.assert_array_equal(inv, [[formula(d, 1, c) for c in drugs] for d in diseases])
    np.testing.assert_array_equal(fwd, [[formula(c, 0, d) for c in drugs] for d in diseases])
    assert inv[0, 0] == 1 * 3 * 0 + 2 * -1 * 1 + 0 * 1 * -1  # 손으로 하나 더: d=0, c=1, r=1 → -2
    assert inv[0, 0] == -2


# 2. 고립 개수 ---------------------------------------------------------------
@needs_splits
@pytest.mark.parametrize("condition", adapter.CONDITIONS)
@pytest.mark.parametrize("fold", FOLDS)
def test_isolated_counts(fold, condition):
    variant = adapter.graph_variant(SPLITS, condition)
    iso_c, iso_d = adapter.isolated_entities(SPLITS, fold, variant)
    common = ranking.read_ids(SPLITS / f"fold{fold}" / "candidates_common.txt")
    assert not (set(iso_c) | set(iso_d)) & common  # common은 어느 조건에서도 고립되지 않는다
    if variant == "keep":
        assert (len(iso_c), len(iso_d)) == (14, 1)
    else:  # remove: 전체 1552/137 중 common 밖 전부가 고립 (remove 연결 약물·질병 = common)
        n_cc = sum(1 for _ in open(SPLITS / f"fold{fold}" / "candidates_common.txt"))
        assert len(iso_c) + len(iso_d) == 1552 + 137 - n_cc


@needs_splits
def test_condition_variants():
    assert {c: adapter.graph_variant(SPLITS, c) for c in adapter.CONDITIONS} == adapter.EXPECTED_VARIANT


# 3. E1 불변 --------------------------------------------------------------
@needs_torch
@needs_splits
@pytest.mark.parametrize("condition", adapter.CONDITIONS)
def test_e1_invariant_to_zeroing(condition):
    model = adapter.EmbeddingDistMult(dummy())
    task = ranking.load_task(SPLITS, 1, "test")
    out = {}
    for z in (True, False):
        fn, info = adapter.make_score_fn(model, SPLITS, 1, condition, zero_isolated=z)
        out[z] = records.rank_queries(fn, task, meta(condition))
    e1 = {z: [r for r in out[z] if r["setting"] == "E1"] for z in out}
    assert e1[True] == e1[False] and len(e1[True]) == 151


# 4. 0 벡터 ---------------------------------------------------------------
@needs_torch
@needs_splits
def test_zero_vectors_condition_b():
    model = adapter.EmbeddingDistMult(dummy())
    fn, info = adapter.make_score_fn(model, SPLITS, 1, "B")
    iso_c, iso_d = adapter.isolated_entities(SPLITS, 1, "remove")
    assert (info["n_isolated_compound"], info["n_isolated_disease"]) == (len(iso_c), len(iso_d))
    assert info == {"direction": "inverse", "relation_id": 30, "graph_variant": "remove", "zero_isolated": True,
                    "n_isolated_compound": len(iso_c), "n_isolated_disease": len(iso_d)}
    task = ranking.load_task(SPLITS, 1, "test")
    drugs = task["drugs_full"]
    diseases = sorted({d for _, d in task["queries"]}) + iso_d
    s = fn(diseases, drugs)
    cols = [drugs.index(c) for c in iso_c]
    assert len(cols) == len(iso_c) > 0
    assert np.all(s[:, cols] == 0.0)
    assert np.all(s[-len(iso_d):, :] == 0.0)
    assert np.count_nonzero(s[:-len(iso_d)][:, [j for j in range(len(drugs)) if j not in set(cols)]]) > 0
    # 모델 파라미터 자체는 건드리지 않는다
    assert model.entity_representations()[iso_c].abs().sum().item() > 0


# 5. 가드 -----------------------------------------------------------------
@needs_torch
@needs_splits
def test_inverse_guard():
    model = adapter.EmbeddingDistMult(dummy(num_relations=23))
    with pytest.raises(ValueError, match=r"계획서 5절: 역관계 학습 필수, 관계 표 크기는 num_relations\(46\)"):
        adapter.make_score_fn(model, SPLITS, 1, "A")
    adapter.make_score_fn(model, SPLITS, 1, "A", direction="forward")  # forward는 자동 전환이 아니라 명시할 때만
    with pytest.raises(TypeError):
        adapter.make_score_fn(dummy(), SPLITS, 1, "A")  # 감싸지 않은 DummyModel


# 6. 방향 차이 --------------------------------------------------------------
@needs_torch
@needs_splits
def test_direction_difference():
    import torch
    model = adapter.EmbeddingDistMult(dummy())
    task = ranking.load_task(SPLITS, 1, "test")
    diseases, drugs = sorted({d for _, d in task["queries"]}), task["drugs_full"]

    def both():
        inv = adapter.make_score_fn(model, SPLITS, 1, "A", direction="inverse")[0](diseases, drugs)
        fwd = adapter.make_score_fn(model, SPLITS, 1, "A", direction="forward")[0](diseases, drugs)
        return inv, fwd

    inv, fwd = both()
    assert not np.allclose(inv, fwd)
    with torch.no_grad():
        model.model.relation_embedding.weight[30] = model.model.relation_embedding.weight[7]
    inv, fwd = both()
    # float32에서 곱셈 순서((d·r)·c vs (c·r)·d)만 달라 생기는 반올림 차이만 허용
    np.testing.assert_allclose(inv, fwd, rtol=1e-5, atol=1e-4)


# 7. 연결 점검 --------------------------------------------------------------
@needs_torch
@needs_splits
@pytest.mark.parametrize("condition", ["A", "B"])
def test_end_to_end(condition):
    model = adapter.EmbeddingDistMult(dummy())
    fn, info = adapter.make_score_fn(model, SPLITS, 1, condition)
    task = ranking.load_task(SPLITS, 1, "test")
    s = records.summarize(records.rank_queries(fn, task, meta(condition)))
    assert (s["E1"]["n"], s["E2"]["n"], s["E3"]["n"]) == (151, 151, 151)
    assert all(0 < v["mrr_micro"] <= 1 for v in s.values())
