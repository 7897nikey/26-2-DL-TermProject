"""run_eval.py 테스트. 실행 (저장소 루트에서):
    /opt/anaconda3/envs/hetkg/bin/python -m pytest -p no:cacheprovider src/eval/tests -q
torch가 없거나 splits/가 없으면 skip.
"""
import hashlib
import inspect
import json
import random
import subprocess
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
import run_eval  # noqa: E402

SPLITS = EVAL.parents[1] / "splits"
N_ENTITIES = 47031
VALID_E1 = (149, 150, 150, 151, 151)

pytestmark = [
    pytest.mark.skipif(adapter.torch is None, reason="torch 없음"),
    pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                       reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행"),
]


def dummy(num_relations=46, seed=0):
    import torch
    from dummy_model import DummyModel
    torch.manual_seed(seed)
    return DummyModel(num_entities=N_ENTITIES, num_relations=num_relations)


# 1. 파일 저장 -------------------------------------------------------------
def test_evaluate_model_files(tmp_path):
    model = adapter.EmbeddingDistMult(dummy())
    args = (model, "dummy", SPLITS, 1, "A", 0, "test", tmp_path)
    summary = run_eval.evaluate_model(*args)

    tsv = tmp_path / "dummy" / "A" / "fold1_seed0_test.tsv"
    meta_path = tmp_path / "dummy" / "A" / "fold1_seed0_test.meta.json"
    assert tsv.exists() and meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert records.summarize(records.read_records(tsv)) == summary == meta["summary"]

    assert set(meta) == {"model_name", "condition", "fold", "seed", "split", "adapter_info", "summary",
                         "manifest_sha256", "git_commit", "git_dirty"}
    assert (meta["model_name"], meta["condition"], meta["fold"], meta["seed"], meta["split"]) == \
        ("dummy", "A", 1, 0, "test")
    assert set(meta["adapter_info"]) == {"direction", "relation_id", "graph_variant", "zero_isolated",
                                         "n_isolated_compound", "n_isolated_disease"}
    assert meta["adapter_info"]["direction"] == "inverse" and meta["adapter_info"]["relation_id"] == 30
    assert meta["manifest_sha256"] == hashlib.sha256((SPLITS / "manifest.json").read_bytes()).hexdigest()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=EVAL, capture_output=True, text=True).stdout.strip()
    assert meta["git_commit"] == (head or "unknown")
    assert isinstance(meta["git_dirty"], bool)
    assert "time" not in meta_path.read_text(encoding="utf-8")

    first = (tsv.read_bytes(), meta_path.read_bytes())
    run_eval.evaluate_model(*args, overwrite=True)
    assert (tsv.read_bytes(), meta_path.read_bytes()) == first
    with pytest.raises(FileExistsError):
        run_eval.evaluate_model(*args)


# 2. 모드 복원 -------------------------------------------------------------
@pytest.mark.parametrize("start_training", [True, False], ids=["train", "eval"])
def test_mode_restored(tmp_path, start_training):
    model = adapter.EmbeddingDistMult(dummy())
    model.train(start_training)
    run_eval.validate(model, SPLITS, 1, "A")
    assert model.training is start_training
    run_eval.evaluate_model(model, "dummy", SPLITS, 1, "A", 0, "valid", tmp_path)
    assert model.training is start_training
    bad = adapter.EmbeddingDistMult(dummy(num_relations=23))
    bad.train(start_training)
    with pytest.raises(ValueError):
        run_eval.validate(bad, SPLITS, 1, "A")
    assert bad.training is start_training  # 예외가 나도 되돌린다


# 3. validate는 valid만 ------------------------------------------------------
def test_validate_signature_has_no_split():
    params = inspect.signature(run_eval.validate).parameters
    assert "split" not in params
    assert list(params) == ["model", "splits_dir", "fold", "condition", "direction"]


@pytest.mark.parametrize("fold", (1, 2, 3, 4, 5))
def test_validate_uses_valid(fold):
    model = adapter.EmbeddingDistMult(dummy())
    score, summary = run_eval.validate(model, SPLITS, fold, "A")
    assert summary["E1"]["n"] == VALID_E1[fold - 1] and summary["E3"]["n"] == 151
    assert score == summary["E1"]["mrr_micro"]
    # test로 평가한 것과는 다른 질의 집합이다
    test_recs = records.rank_queries(adapter.make_score_fn(model, SPLITS, fold, "A")[0],
                                     ranking.load_task(SPLITS, fold, "test"), run_eval_meta(fold))
    assert records.summarize(test_recs)["E1"]["mrr_micro"] != score


def run_eval_meta(fold):
    return {"model": "x", "condition": "A", "fold": fold, "seed": 0, "split": "test"}


# 4. 학습 반영 점검 ------------------------------------------------------------
EPOCHS, LR, K, BATCH = 100, 0.1, 10, 32


def test_training_improves_validation():
    import torch
    from dataset import add_inverse_relations, create_train_loader
    from dummy_model import DummyModel
    from negative_sampling import sample_negative_batch
    from trainer import train_one_epoch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    fd = SPLITS / "fold1"
    ctd = [tuple(map(int, r)) for r in ranking.read_tsv(fd / "keep" / "train.tsv") if int(r[1]) == 7]
    assert len(ctd) == 453
    triples = add_inverse_relations(torch.tensor(ctd, dtype=torch.long), 23)
    assert triples.shape == (906, 3) and set(triples[:, 1].tolist()) == {7, 30}
    pool = torch.tensor(sorted(ranking.read_ids(fd / "keep" / "neg_pool_U.txt")), dtype=torch.long)

    model = DummyModel(num_entities=N_ENTITIES, num_relations=46)
    wrapped = adapter.EmbeddingDistMult(model)
    before, s_before = run_eval.validate(wrapped, SPLITS, 1, "A")

    loader = create_train_loader(triples, batch_size=BATCH)
    opt = torch.optim.Adagrad(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        train_one_epoch(model=model, train_loader=loader, optimizer=opt, negative_sampler=sample_negative_batch,
                        device=torch.device("cpu"), sampling_type="U", neg_pool=pool, entity_to_type=None,
                        known_positives=set(), k=K)  # 계획서 6절: 학습 중 음성 필터링 없음
    after, s_after = run_eval.validate(wrapped, SPLITS, 1, "A")

    print("\n학습 전", {k: v["mrr_micro"] for k, v in s_before.items()},
          "\n학습 후", {k: v["mrr_micro"] for k, v in s_after.items()})
    assert after > before


# 5. 가드 -----------------------------------------------------------------
def test_validate_inverse_guard():
    with pytest.raises(ValueError, match="계획서 5절"):
        run_eval.validate(adapter.EmbeddingDistMult(dummy(num_relations=23)), SPLITS, 1, "A")


# 0단계(4단계 보완): NaN → null, git_dirty 범위 -----------------------------------
def test_meta_nan_written_as_null(tmp_path, monkeypatch):
    orig = records.summarize

    def summarize_with_empty(recs):  # E1에 질의가 없는 경우를 흉내
        return orig([r for r in recs if r["setting"] != "E1"])

    monkeypatch.setattr(run_eval.records, "summarize", summarize_with_empty)
    model = adapter.EmbeddingDistMult(dummy())
    summary = run_eval.evaluate_model(model, "dummy", SPLITS, 1, "A", 0, "test", tmp_path)
    assert summary["E1"]["n"] == 0 and np.isnan(summary["E1"]["mrr_micro"])

    meta_path = tmp_path / "dummy" / "A" / "fold1_seed0_test.meta.json"
    text = meta_path.read_text(encoding="utf-8")
    assert "NaN" not in text
    raw = json.loads(text, parse_constant=lambda c: pytest.fail(f"비표준 JSON 상수 {c}"))
    assert raw["summary"]["E1"]["mrr_micro"] is None and raw["summary"]["E1"]["n"] == 0
    back = run_eval.read_meta(meta_path)
    assert np.isnan(back["summary"]["E1"]["mrr_micro"]) and back["summary"]["E2"] == summary["E2"]


def test_git_dirty_scope(monkeypatch):
    calls = []

    def fake_git(*args):
        calls.append(args)
        return "abc\n" if args[0] == "rev-parse" else ""

    monkeypatch.setattr(run_eval, "_git", fake_git)
    assert ("status", "--porcelain", "--", "src", "configs") not in calls
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        run_eval.evaluate_model(adapter.EmbeddingDistMult(dummy()), "dummy", SPLITS, 1, "A", 0, "test", d)
        meta = run_eval.read_meta(Path(d) / "dummy" / "A" / "fold1_seed0_test.meta.json")
    assert ("status", "--porcelain", "--", "src", "configs") in calls
    assert meta["git_dirty"] is False and meta["git_commit"] == "abc"


def test_extra_meta_clash(tmp_path):
    with pytest.raises(ValueError, match="겹친다"):
        run_eval.evaluate_model(adapter.EmbeddingDistMult(dummy()), "dummy", SPLITS, 1, "A", 0, "test", tmp_path,
                                extra_meta={"fold": 2})
    assert not (tmp_path / "dummy").exists()  # 평가 전에 막는다
