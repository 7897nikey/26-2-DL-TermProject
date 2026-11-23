"""libkge_job.py(계획서 E1 기준 학습 중 검증)와 5단계 보완 테스트. libkge 환경에서 실행 (저장소 루트에서):
    /opt/anaconda3/envs/libkge/bin/python -m pytest -p no:cacheprovider src/eval/tests -q
kge가 없으면(hetkg 환경) 이 파일만 skip.

준비(세션당 한 번, 두 학습을 동시에):
- main: fold 1 조건 A(keep) 연결 노드만, 외부 id 정수, 번호 순서 섞음, reciprocal(distmult),
        plan_valid.yaml을 import한 설정, 6 에폭 → 검증 2·4·6, 체크포인트 2 에폭마다 전부 보관
- wrongB: 같은 데이터로 user.condition: B → 첫 검증(2 에폭)에서 학습이 에러로 멈춰야 한다
"""
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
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
import libkge_job  # noqa: E402
import ranking  # noqa: E402
import run_eval  # noqa: E402

FOLD = 1
EPOCHS = 6
CTD, N_REL = 7, 23

pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")

# 팀 설정에 넣는 줄 (plan_valid.yaml 맨 위 주석과 같다)
PLAN_LINES = """modules: [libkge_job]
import: [libkge/plan_valid]
eval.type: plan_e1_valid
valid.split: valid
valid.metric: e1_mrr_micro_valid
valid.metric_max: true
valid.every: 2
valid.last: false
valid.early_stopping.patience: 3
valid.early_stopping.threshold.metric_value: 0.0
train.checkpoint.every: 2
train.checkpoint.keep: 0
user:
  splits_dir: {splits}
  fold: {fold}
  condition: {condition}
"""


def plan_config(dataset_dir, condition, epochs):
    return _data.base_config(dataset_dir, True, epochs) + PLAN_LINES.format(splits=SPLITS, fold=FOLD,
                                                                            condition=condition)


def read_trace(run):
    import yaml
    out = []
    with open(run / "trace.yaml", encoding="utf-8") as f:
        for line in f:
            if "e1_mrr_micro_valid" in line:  # 다른 줄에는 safe_load가 못 읽는 torch 객체 태그가 있다
                out.append(yaml.safe_load(line))
    return [t for t in out if t.get("job") == "eval"]


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("libkge_job")
    ds = _data.build_dataset(root / "dsA", "index", False, seed=3)
    env = dict(os.environ, PYTHONPATH=str(EVAL))  # LibKGE가 libkge_job과 libkge/plan_valid.yaml을 찾게
    spec = {}
    for name, condition, epochs in (("main", "A", EPOCHS), ("wrongB", "B", 2)):
        cfg = root / f"{name}.yaml"
        cfg.write_text(plan_config(ds, condition, epochs), encoding="utf-8")
        spec[name] = (cfg, root / f"run_{name}", root / f"{name}.log")
    codes = _data.run_kge_parallel(spec, cwd=root, env=env)  # timeout·자식 정리 포함
    assert codes["main"] == 0, (root / "main.log").read_text()[-3000:]
    return {"root": root, "ds": ds, "main": root / "run_main", "wrongB": root / "run_wrongB",
            "codes": codes, "wrongB_log": (root / "wrongB.log").read_text()}


# 1. trace에 2 epoch마다 --------------------------------------------------------
def test_trace_every_two_epochs(runs):
    trace = read_trace(runs["main"])
    assert [t["epoch"] for t in trace] == [2, 4, 6]
    for t in trace:
        assert t["split"] == "valid" and t["e1_n_valid"] == 149 and t["sampling_verified"] is True
        assert {"e1_mrr_macro_valid", "e2_mrr_micro_valid", "e3_mrr_micro_valid"} <= set(t)


# 2. 일치 검증 -------------------------------------------------------------
def test_trace_equals_offline_validate(runs):
    errs = []
    for t in read_trace(runs["main"]):
        with la.LibKGEModel(runs["main"] / f"checkpoint_{t['epoch']:05d}.pt", SPLITS) as w:
            score, summary = run_eval.validate(w, SPLITS, FOLD, "A")
        errs += [abs(t["e1_mrr_micro_valid"] - score), abs(t["e1_mrr_macro_valid"] - summary["E1"]["mrr_macro"]),
                 abs(t["e2_mrr_micro_valid"] - summary["E2"]["mrr_micro"]),
                 abs(t["e3_mrr_micro_valid"] - summary["E3"]["mrr_micro"])]
    print(f"\n[일치 검증] trace vs 체크포인트 validate 최대 오차 {max(errs):.3g}")
    assert max(errs) <= 1e-9


# 3. 최고 체크포인트 ----------------------------------------------------------
def test_best_checkpoint_matches_select(runs):
    import torch
    run = runs["main"]
    sel = run_eval.select_checkpoint(sorted(run.glob("checkpoint_*.pt")), SPLITS, FOLD, "A")
    best_epoch = torch.load(run / "checkpoint_best.pt", map_location="cpu")["epoch"]
    trace = {t["epoch"]: t["e1_mrr_micro_valid"] for t in read_trace(run)}
    print(f"\n[최고 체크포인트] LibKGE best epoch {best_epoch}, select_checkpoint epoch {sel['epoch']}, "
          f"곡선 {[(c['epoch'], round(c['e1_mrr_micro_valid'], 4)) for c in sel['curve']]}")
    assert sel["epoch"] == best_epoch
    assert [c["epoch"] for c in sel["curve"]] == sorted(trace)
    assert all(abs(c["e1_mrr_micro_valid"] - trace[c["epoch"]]) <= 1e-9 for c in sel["curve"])
    assert sel["checkpoint"] == str(run / f"checkpoint_{best_epoch:05d}.pt")
    with pytest.raises(ValueError, match="빠져 있다"):  # 검증 에폭 체크포인트가 빠지면 사후 재현 불가
        run_eval.select_checkpoint([run / "checkpoint_00002.pt", run / "checkpoint_00006.pt"], SPLITS, FOLD, "A")


@pytest.mark.parametrize("scores, expected", [
    ([0.1, 0.2, 0.3], (2, 3, False)),
    ([0.3, 0.2, 0.1, 0.1], (0, 4, True)),             # 3번 연속 개선 없음 → 4번째 검증 뒤 멈춤
    ([0.3, 0.2, 0.1, 0.1, 0.9], (0, 4, True)),        # 멈춘 뒤 값은 보지 않는다
    ([0.1, 0.3, 0.3, 0.2, 0.2, 0.2], (1, 5, True)),   # 동점이면 첫 번째가 최고 (LibKGE Metric.best_index)
    ([0.1, 0.3, 0.2, 0.25, 0.4], (4, 5, False)),
])
def test_plan_early_stopping(scores, expected):
    assert run_eval.plan_early_stopping(scores, patience=3) == expected


# 4. 잘못된 조건으로 시작 --------------------------------------------------------
def test_wrong_condition_stops_training(runs):
    assert runs["codes"]["wrongB"] != 0
    log = runs["wrongB_log"]
    assert "학습 그래프와 맞지 않는다" in log and "B(remove/train.tsv)" in log
    assert not (runs["wrongB"] / "checkpoint_best.pt").exists()
    assert not (runs["wrongB"] / "checkpoint_00002.pt").exists()  # 첫 검증에서 멈춰 2 에폭 체크포인트가 없다


def test_plan_config_guard():
    from kge import Config
    c = Config()
    c.set("eval.type", "entity_ranking")
    with pytest.raises(ValueError, match="valid.every: 2"):
        libkge_job.check_plan_config(c)


# 5. check_sampling --------------------------------------------------------
def test_check_sampling(runs, tmp_path):
    with la.LibKGEModel(runs["main"] / f"checkpoint_{EPOCHS:05d}.pt", SPLITS) as w:
        ok = la.check_sampling(w, SPLITS, FOLD, "A")
        assert ok["sampling_verified"] is True and ok["pure_uniform"] and ok["filtering_off"]
        assert ok["n_negative_pool"] == len(ranking.read_ids(SPLITS / "fold1" / "keep" / "neg_pool_U.txt"))
        for cond in ("C", "A_prime", "D"):
            with pytest.raises(ValueError, match="커스텀 샘플러 필요"):
                la.check_sampling(w, SPLITS, FOLD, cond)
        with pytest.raises(ValueError, match="neg_pool_U"):  # keep 데이터셋으로 B를 주장: 개체 집합이 다르다
            la.check_sampling(w, SPLITS, FOLD, "B")

    # 고립 노드까지 넣은 데이터셋 + 조건 A → 에러 (학습 그래프 대조는 통과하는데 오답 후보가 다르다)
    ds_all = _data.build_dataset(tmp_path / "dsAll", "index", False, seed=4, all_entities=True)
    w_all = la.LibKGEModel.from_model(_data.untrained_model(ds_all), SPLITS)
    assert len(w_all.missing_entities) == 0
    la.check_against_split(w_all, SPLITS, FOLD, "A")
    with pytest.raises(ValueError, match="고립 노드나 다른 그래프 노드"):
        la.check_sampling(w_all, SPLITS, FOLD, "A")

    # 커스텀(순정 uniform 아님) → 경고 + 기록만, verified False
    w_freq = la.LibKGEModel.from_model(_data.untrained_model(runs["ds"], negative_sampling={
        "sampling_type": "frequency"}), SPLITS)
    with pytest.warns(UserWarning, match="순정 LibKGE uniform이 아니다"):
        out = la.check_sampling(w_freq, SPLITS, FOLD, "C")
    assert out["sampling_verified"] is False and out["negative_sampling"]["sampling_type"] == "frequency"


def test_evaluate_checkpoint_records_sampling(runs, tmp_path):
    ckpt = runs["main"] / f"checkpoint_{EPOCHS:05d}.pt"
    la.evaluate_checkpoint(ckpt, "distmult_libkge", SPLITS, FOLD, "A", 0, "test", tmp_path)
    meta = run_eval.read_meta(tmp_path / "distmult_libkge" / "A" / "fold1_seed0_test.meta.json")
    assert meta["sampling_verified"] is True
    assert meta["negative_sampling"]["sampling_type"] == "uniform"
    assert meta["negative_sampling"]["num_samples"]["s"] == 10 and meta["negative_sampling"]["num_samples"]["o"] == 10
    assert meta["sampling_check"]["pure_uniform"] is True


# 6. 0단계 보완 -------------------------------------------------------------
def test_dataset_dir_option(runs, tmp_path):
    import torch
    from kge.util.io import load_checkpoint
    src = runs["main"] / f"checkpoint_{EPOCHS:05d}.pt"
    ck = torch.load(src, map_location="cpu")
    ck["config"].set("dataset.name", str(tmp_path / "moved_away"))  # 학습 때의 데이터 폴더가 없어진 상황
    moved = tmp_path / "moved.pt"
    torch.save(ck, moved)
    copy = shutil.copytree(runs["ds"], tmp_path / "ds_copy")

    with pytest.raises(Exception):
        la.LibKGEModel(moved, SPLITS)
    task = ranking.load_task(SPLITS, FOLD, "valid")
    diseases, drugs = sorted({d for _c, d in task["queries"]}), task["drugs_full"]
    with la.LibKGEModel(moved, SPLITS, dataset_dir=copy) as w, la.LibKGEModel(src, SPLITS) as ref:
        assert Path(w.libkge_dataset_folder) == Path(copy).resolve()
        a = adapter.make_score_fn(w, SPLITS, FOLD, "A")[0](diseases, drugs)
        b = adapter.make_score_fn(ref, SPLITS, FOLD, "A")[0](diseases, drugs)
        np.testing.assert_array_equal(a, b)
        assert load_checkpoint(str(src))["config"].get("dataset.name") == str(runs["ds"])


def test_temp_log_folders_cleaned(runs):
    tmpdir = Path(tempfile.gettempdir())
    before = {p.name for p in tmpdir.iterdir() if p.name.startswith("kge-")}
    log_size = (runs["main"] / "kge.log").stat().st_size
    w = la.LibKGEModel(runs["main"] / "checkpoint_00002.pt", SPLITS)
    own = Path(w._tmp.name)
    assert own.exists()
    run_eval.validate(w, SPLITS, FOLD, "A")
    w.close()
    after = {p.name for p in tmpdir.iterdir() if p.name.startswith("kge-")}
    assert not own.exists() and after == before
    assert (runs["main"] / "kge.log").stat().st_size == log_size  # 체크포인트 폴더 로그에 덧붙지 않음


def test_integer_x_type(tmp_path):
    import torch
    ds = _data.build_dataset(tmp_path / "dsXint", "index", True, seed=5, inverse_naming="offset", ctd_only=True)
    ext = [line.split("\t")[1].strip() for line in open(ds / "relation_ids.del", encoding="utf-8")]
    assert sorted(map(int, ext)) == list(range(46)) and ext != [str(i) for i in range(46)]
    kge_model = _data.untrained_model(ds)
    w = la.LibKGEModel.from_model(kge_model, SPLITS)
    assert (w.inverse_mode, w.inverse_rule, w.relation_id_format, w.num_relations) == ("X", "offset+23", "index", 46)
    assert w.lib_rel_of[CTD + N_REL] == ext.index("30") and w.lib_rel_of[CTD] == ext.index("7")

    task = ranking.load_task(SPLITS, FOLD, "valid")
    diseases = sorted({d for _c, d in task["queries"]})
    drugs = [c for c in task["drugs_full"] if c in set(w.lib_to_our_entity.tolist())]
    ours = adapter.make_score_fn(w, SPLITS, FOLD, "A", zero_isolated=False)[0](diseases, drugs)
    our2lib = {o: lib for lib, o in enumerate(w.lib_to_our_entity.tolist())}
    with torch.no_grad():
        d_lib = torch.tensor([our2lib[d] for d in diseases])
        ref = kge_model.score_sp(d_lib, torch.full_like(d_lib, ext.index("30"))).numpy()
    np.testing.assert_allclose(ours, ref[:, [our2lib[c] for c in drugs]], rtol=0, atol=1e-6)

    # 23 이상 번호가 일부만 있으면 에러
    with pytest.raises(ValueError):
        la.LibKGEModel.from_model(_data.untrained_model(_partial_int_dataset(ds, tmp_path)), SPLITS)


def _partial_int_dataset(ds, tmp_path):
    bad = shutil.copytree(ds, tmp_path / "dsXint_partial")
    lines = (bad / "relation_ids.del").read_text(encoding="utf-8").splitlines()
    keep = [ln for ln in lines if int(ln.split("\t")[1]) != 45]  # 45 하나를 뺀다
    (bad / "relation_ids.del").write_text("\n".join(f"{i}\t{ln.split(chr(9))[1]}" for i, ln in enumerate(keep))
                                          + "\n", encoding="utf-8")
    yaml_path = bad / "dataset.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8").replace("num_relations: 46", "num_relations: 45"),
                         encoding="utf-8")
    return bad


def test_from_model_shares_parameters(runs):
    with la.LibKGEModel(runs["main"] / "checkpoint_00002.pt", SPLITS) as w:
        w2 = la.LibKGEModel.from_model(w.kge, SPLITS)
        assert w2.checkpoint_path is None and w2.describe() == w.describe()
        assert w2.entity_representations().data_ptr() != 0
        w2.close()  # 체크포인트 없이 만든 것은 지울 임시 폴더가 없다


def test_sampling_filtering_and_train_type(runs):
    # 학습 중 음성 필터링 → 에러 (계획서 6절)
    w = la.LibKGEModel.from_model(_data.untrained_model(runs["ds"], negative_sampling={
        "filtering": {"o": True}}), SPLITS)
    with pytest.raises(ValueError, match="계획서 6절"):
        la.check_sampling(w, SPLITS, FOLD, "A")
    # user.allow_negative_filtering: true면 경고로 낮추고 기록
    w = la.LibKGEModel.from_model(_data.untrained_model(runs["ds"], negative_sampling={
        "filtering": {"o": True}}, user={"allow_negative_filtering": True}), SPLITS)
    with pytest.warns(UserWarning, match="계획서 6절"):
        out = la.check_sampling(w, SPLITS, FOLD, "A")
    assert out["filtering_off"] is False and out["allow_negative_filtering"] is True
    assert out["sampling_verified"] is True
    # negative sampling이 아닌 학습 → 에러
    for train_type in ("KvsAll", "1vsAll"):
        w = la.LibKGEModel.from_model(_data.untrained_model(runs["ds"], train={"type": train_type}), SPLITS)
        with pytest.raises(ValueError, match="train.type: negative_sampling 필요"):
            la.check_sampling(w, SPLITS, FOLD, "A")


def _plan_ok_config():
    from kge import Config
    c = Config()
    for line in libkge_job.REQUIRED_LINES.splitlines():
        k, v = line.split(": ", 1)
        c.set(k, {"true": True, "false": False}.get(v, int(v) if v.isdigit() else
                                                   float(v) if v.replace(".", "").isdigit() else v))
    c.set("train.type", "negative_sampling")
    c.set("train.max_epochs", 6)
    c.set("user.splits_dir", str(SPLITS), create=True)
    c.set("user.fold", 1, create=True)
    c.set("user.condition", "A", create=True)
    return c


def test_plan_config_sampling_guards():
    c = _plan_ok_config()
    libkge_job.check_plan_config(c)  # 기준 설정은 통과
    c.set("train.type", "KvsAll")
    with pytest.raises(ValueError, match="train.type: negative_sampling 필요"):
        libkge_job.check_plan_config(c)
    c = _plan_ok_config()
    c.set("negative_sampling.filtering.s", True)
    with pytest.raises(ValueError, match="계획서 6절"):
        libkge_job.check_plan_config(c)
    c.set("user.allow_negative_filtering", True, create=True)
    libkge_job.check_plan_config(c)
