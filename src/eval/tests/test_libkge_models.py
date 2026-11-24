"""DistMult 밖의 LibKGE 모델(TransE, ComplEx) 원본 대조. libkge 환경에서 실행 (kge 없으면 skip).

test_libkge_adapter.py 4단계 원본 대조와 같은 방식:
우리 래퍼(adapter.make_score_fn → LibKGEModel.score_with)의 [질병 x 약물] 점수 == LibKGE 자체 score_sp(d, CtD_inv).

준비: fold 1 조건 A(keep)의 CtD만 X형(역관계 CtD_inv 포함)으로 넣은 작은 데이터셋에서 2 에폭씩 동시에 학습.
(래퍼의 점수 계산을 보는 테스트라 학습 그래프 전체는 필요 없다. 학습 그래프 대조는 test_libkge_adapter.py.)
- transe      : TransE, l_norm 1, 정규화·dropout 없음
- transe_norm : configs/replication TransE와 같은 임베더 설정
                (entity_embedder.normalize.p 2 + dropout, relation dropout, lp 정규화, xavier, kl loss)
- complex     : ComplEx
num_samples는 계획서 값(s 3 / p 0 / o 110).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("kge")

import _libkge_data as _data  # noqa: E402

EVAL = _data.EVAL
SPLITS = _data.SPLITS
sys.path.insert(0, str(EVAL))
import adapter  # noqa: E402
import libkge_adapter as la  # noqa: E402
import ranking  # noqa: E402
import records  # noqa: E402

FOLD, CTD, N_REL = 1, 7, 23
EPOCHS = 2
KINDS = ("transe", "transe_norm", "complex")

pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")

COMMON = """job.type: train
job.device: cpu
dataset.name: {ds}
dataset.pickle: False
random_seed: {{default: 0, python: 0, torch: 0, numpy: 0}}
train: {{type: negative_sampling, max_epochs: {epochs}, batch_size: 256,
        optimizer: {{default: {{type: Adagrad, args: {{lr: 0.05}}}}}}}}
negative_sampling: {{num_samples: {{s: 3, p: 0, o: 110}}}}
lookup_embedder: {{dim: 16}}
valid.every: 0
train.checkpoint.every: 1
"""
MODEL_LINES = {
    "transe": "model: transe\ntranse: {l_norm: 1.0}\n",
    # configs/replication/hetionet-fold1-*-with-inverse-transe.yaml의 임베더 설정 (dim·lr·에폭만 줄임)
    "transe_norm": """model: transe
train.loss: kl
lookup_embedder:
  initialize: xavier_normal_
  initialize_args: {xavier_normal_: {gain: 1.0}}
  regularize: lp
  regularize_args: {p: 2, weighted: false}
transe:
  l_norm: 1.0
  entity_embedder:
    dropout: 0.064239545725286
    normalize: {p: 2.0}
    regularize_weight: 1.8529932573437773e-06
  relation_embedder:
    dropout: 0.0006243246607482433
    normalize: {p: -1.0}
    regularize_weight: 1.5290994476527061e-06
""",
    "complex": "model: complex\n",
}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("libkge_models")
    ds = _data.build_dataset(root / "dsXctd", "name", True, seed=7, ctd_only=True)
    spec = {}
    for kind in KINDS:
        cfg = root / f"{kind}.yaml"
        cfg.write_text(COMMON.format(ds=ds, epochs=EPOCHS) + MODEL_LINES[kind], encoding="utf-8")
        spec[kind] = (cfg, root / f"run_{kind}", root / f"{kind}.log")
    codes = _data.run_kge_parallel(spec, cwd=root)
    for kind, code in codes.items():
        assert code == 0, (root / f"{kind}.log").read_text()[-2000:]
    out = {kind: la.LibKGEModel(root / f"run_{kind}" / f"checkpoint_{EPOCHS:05d}.pt", SPLITS) for kind in KINDS}
    yield out
    for w in out.values():
        w.close()


def _task():
    task = ranking.load_task(SPLITS, FOLD, "valid")
    return task, sorted({d for _c, d in task["queries"]}), task["drugs_full"]


def _lib_rel(w):
    import torch
    return torch.tensor([w.lib_rel_of[CTD + N_REL]])


def _ref_scores(w, diseases):
    """LibKGE 자체 점수: score_sp(d, CtD_inv) [질병 x LibKGE 전체 개체]."""
    import torch
    our2lib = {o: lib for lib, o in enumerate(w.lib_to_our_entity.tolist())}
    d_lib = torch.tensor([our2lib[d] for d in diseases])
    with torch.no_grad():
        ref = w.kge.score_sp(d_lib, _lib_rel(w).expand(len(d_lib)))
    return ref.numpy().astype(np.float64), our2lib


# 1. 원본 대조 --------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_scores_match_libkge(models, kind):
    import torch
    w = models[kind]
    assert (w.inverse_mode, w.libkge_model) == ("X", "complex" if kind == "complex" else "transe")
    _t, diseases, drugs = _task()
    ours = adapter.make_score_fn(w, SPLITS, FOLD, "A", zero_isolated=False)[0](diseases, drugs)
    ref, our2lib = _ref_scores(w, diseases)

    present = [j for j, c in enumerate(drugs) if c in our2lib]
    missing = [j for j, c in enumerate(drugs) if c not in our2lib]
    assert present and missing
    err = float(np.abs(ours[:, present] - ref[:, [our2lib[drugs[j]] for j in present]]).max())
    scale = float(np.abs(ref).max())

    # LibKGE 데이터에 없는 약물 = 0 벡터: LibKGE 점수식에 o = 0을 넣은 값과 같아야 한다
    with torch.no_grad():
        d_emb = w.kge.get_s_embedder().embed(torch.tensor([our2lib[d] for d in diseases]))
        p_emb = w.kge.get_p_embedder().embed(_lib_rel(w)).expand(len(diseases), -1)
        zero = torch.zeros((1, d_emb.shape[1]), dtype=d_emb.dtype)
        ref0 = w.kge.get_scorer().score_emb(d_emb, p_emb, zero, combine="sp_").numpy().astype(np.float64)
    err0 = float(np.abs(ours[:, missing] - ref0).max())
    print(f"\n[{kind}] 원본 대조 최대 절대 오차 {err:.3g} (점수 크기 최대 {scale:.3g}), 0 벡터 약물 {err0:.3g}")
    assert err <= 1e-5 * max(1.0, scale) and err0 <= 1e-5 * max(1.0, scale)
    if kind == "complex":
        assert np.all(ours[:, missing] == 0.0)  # 곱셈형: 0 벡터 약물 점수는 0


def test_normalize_config_active(models):
    """transe_norm은 원논문 설정대로 개체 정규화(p=2)·dropout이 켜져 있고, 래퍼 표현은 정규화된 가중치 그대로."""
    import torch
    w = models["transe_norm"]
    cfg = w.kge.config
    assert cfg.get("transe.entity_embedder.normalize.p") == 2.0
    assert cfg.get("transe.entity_embedder.dropout") > 0
    assert w.training is False  # 체크포인트에서 읽은 모델은 eval 모드 (dropout 꺼짐)
    with torch.no_grad():
        rep = w.entity_representations().numpy()
        raw = w.kge.get_s_embedder()._embeddings.weight.numpy()
    present = w.lib_to_our_entity
    norms = np.linalg.norm(rep[present], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), (norms.min(), norms.max())
    np.testing.assert_array_equal(rep[present], raw)
    missing = np.array(w.missing_entities)
    assert np.all(rep[missing] == 0.0)
    # 평가 중 dropout이 들지 않는다: 학습 모드에서 불러도 점수가 같고, 모드는 되돌린다
    _t, diseases, drugs = _task()
    a = adapter.make_score_fn(w, SPLITS, FOLD, "A")[0](diseases, drugs)
    w.train(True)
    try:
        b = adapter.make_score_fn(w, SPLITS, FOLD, "A")[0](diseases, drugs)
    finally:
        w.eval()
    np.testing.assert_array_equal(a, b)


# 2. 0 벡터 처리 (계획서 7절) ----------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_zero_isolated_disease(models, kind):
    """조건 B(remove)에서 고립된 질병을 0 벡터로 바꾼 뒤의 점수.

    계획서 7절: DistMult(곱셈형)에서는 고립 질병 쿼리의 모든 약물 점수가 같아진다.
    "TransE에서는 질병 임베딩이 0이어도 약물마다 점수가 다를 수 있다" → score = −‖0 + r − c‖₁.
    ComplEx도 곱셈형이라 DistMult처럼 모든 약물 점수가 0이다.
    """
    import torch
    w = models[kind]
    iso_c, iso_d = adapter.isolated_entities(SPLITS, FOLD, "remove")
    keep_iso_c, keep_iso_d = adapter.isolated_entities(SPLITS, FOLD, "keep")
    targets = sorted(set(iso_d) - set(keep_iso_d))  # keep에는 연결, remove에서만 고립
    assert targets
    drugs = ranking.load_task(SPLITS, FOLD, "test")["drugs_full"]
    score_fn, info = adapter.make_score_fn(w, SPLITS, FOLD, "B")
    assert info["n_isolated_disease"] == len(iso_d)
    s = score_fn(targets, drugs)

    with torch.no_grad():
        rep = w.entity_representations().clone()
        rep[torch.as_tensor(iso_c + iso_d)] = 0
        p = w.kge.get_p_embedder().embed(_lib_rel(w))
        c = rep[torch.as_tensor(drugs)]
    if kind == "complex":
        assert np.all(s == 0.0)  # 모든 약물 동점
        return
    # TransE: 약물마다 점수가 다르다 (0 벡터 약물은 모두 −‖r‖₁로 같다)
    expect = -(p - c).abs().sum(dim=1).numpy().astype(np.float64)
    assert np.abs(s - expect[None, :]).max() <= 1e-4
    connected = [j for j, x in enumerate(drugs) if x not in set(iso_c) and x in set(w.lib_to_our_entity.tolist())]
    assert np.ptp(s[0, connected]) > 0  # 동점이 아니다
    zero_cols = [j for j, x in enumerate(drugs) if x in set(iso_c)]
    assert np.allclose(s[0, zero_cols], -float(p.abs().sum()), atol=1e-4)
    n_distinct = len(np.unique(s[0]))
    print(f"\n[{kind}] 고립 질병 {targets[0]}의 약물 점수: 서로 다른 값 {n_distinct}개 / 약물 {len(drugs)}개")


@pytest.mark.parametrize("kind", KINDS)
def test_e1_unaffected_by_zeroing(models, kind):
    """E1 후보·질의는 common(두 그래프 모두 연결)이라 0 벡터 처리와 무관하다 (TransE·ComplEx에서도)."""
    task = ranking.load_task(SPLITS, FOLD, "test")
    meta = {"model": kind, "condition": "B", "fold": FOLD, "seed": 0, "split": "test"}
    with_zero = records.rank_queries(adapter.make_score_fn(models[kind], SPLITS, FOLD, "B")[0], task, meta)
    without = records.rank_queries(adapter.make_score_fn(models[kind], SPLITS, FOLD, "B", zero_isolated=False)[0],
                                   task, meta)
    e1 = [r for r in with_zero if r["setting"] == "E1"]
    assert e1 and e1 == [r for r in without if r["setting"] == "E1"]
