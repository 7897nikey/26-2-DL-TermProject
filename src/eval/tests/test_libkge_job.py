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
import sys
import tempfile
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
valid.early_stopping.patience: 10
valid.early_stopping.threshold.metric_value: 0.0
train.checkpoint.every: 2
train.checkpoint.keep: 0
user:
  splits_dir: {splits}
  fold: {fold}
  condition: {condition}
"""
ALLOW_USER_LINE = "  allow_nonplan_sampling: true\n"  # 빠른 테스트(R형, num_samples 10)는 계획서 밖


def plan_config(dataset_dir, condition, epochs):
    return (_data.base_config(dataset_dir, True, epochs) +
            PLAN_LINES.format(splits=SPLITS, fold=FOLD, condition=condition) + ALLOW_USER_LINE)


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
    hashes = la.id_map_hashes(la.LibKGEModel.from_model(_data.untrained_model(runs["ds"]), SPLITS).kge.dataset)
    for t in trace:
        # allow_nonplan_sampling(R형, num_samples 10)이라 verified=False
        assert t["split"] == "valid" and t["e1_n_valid"] == 149 and t["sampling_verified"] is False
        assert {"e1_mrr_macro_valid", "e2_mrr_micro_valid", "e3_mrr_micro_valid"} <= set(t)
        assert {k: t[k] for k in hashes} == hashes  # 데이터 폴더 번호표 sha256 (L1 대조용)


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
        with pytest.warns(UserWarning, match="계획서와 다르다"):
            ok = la.check_sampling(w, SPLITS, FOLD, "A")
        assert ok["sampling_verified"] is False and ok["pure_uniform"] and ok["filtering_off"]
        assert len(ok["nonplan_sampling"]) == 2  # R형 + num_samples 10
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
    assert meta["sampling_verified"] is False and meta["sampling_check"]["allow_nonplan_sampling"] is True
    assert meta["id_map_verified"] is True  # libkge_job으로 학습 → trace의 번호표와 일치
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
        d, d2 = w.describe(), w2.describe()
        assert (d.pop("id_map_verified"), d2.pop("id_map_verified")) == (True, None)  # 메모리 속 모델은 대조 대상 없음
        assert w2.checkpoint_path is None and d2 == d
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
    assert out["sampling_signature"]["filtering"] == {"s": False, "p": False, "o": True}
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
    c.set("model", "distmult")
    c.set("negative_sampling.num_samples.s", 3)
    c.set("negative_sampling.num_samples.o", 110)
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


# 7. 리뷰(eval_review.md) 회귀 -------------------------------------------------------
# H1·M1: 계획서 5·6절 음성 샘플링 (X형, head 3 / tail 110 / 관계 0)
PLAN_NS = {"num_samples": {"s": 3, "p": 0, "o": 110}}


@pytest.fixture(scope="module")
def ds_x(tmp_path_factory):
    """조건 A의 X형 데이터셋 (libkge_dataset.build 기본값 = 계획서 5절)."""
    import libkge_dataset
    out = tmp_path_factory.mktemp("dsX_plan") / "fold1-A"
    libkge_dataset.build(SPLITS, FOLD, "A", out, id_format="index")
    return out


def test_resolved_num_samples():
    from kge import Config
    c = Config()
    assert la.resolved_num_samples(c) == {"s": 3, "p": 0, "o": 3}  # LibKGE 기본값: o=-1 → s와 같다
    c.set("negative_sampling.num_samples.s", -1)
    c.set("negative_sampling.num_samples.o", 110)
    assert la.resolved_num_samples(c) == {"s": 110, "p": 0, "o": 110}


def test_reciprocal_rejected_even_with_plan_num_samples(runs):
    """R형은 num_samples가 3/110이어도 CtD_inv의 약물 대체 음성이 3개뿐 → 막는다 (옛 코드: verified=True)."""
    w = la.LibKGEModel.from_model(_data.untrained_model(runs["ds"], "reciprocal_relations_model",
                                                        allow_nonplan=False, negative_sampling=PLAN_NS), SPLITS)
    assert w.inverse_mode == "R"
    with pytest.raises(ValueError, match="R형"):
        la.check_sampling(w, SPLITS, FOLD, "A")


def test_default_num_samples_rejected(ds_x):
    """LibKGE 기본 num_samples(o=-1 → 3)는 tail 110이 아니다 → 막는다 (옛 코드: verified=True)."""
    w = la.LibKGEModel.from_model(_data.untrained_model(ds_x, allow_nonplan=False), SPLITS)
    assert w.inverse_mode == "X"
    with pytest.raises(ValueError, match="num_samples"):
        la.check_sampling(w, SPLITS, FOLD, "A")
    # 허용 옵션 → 경고 + verified=False + 이유 기록
    w = la.LibKGEModel.from_model(_data.untrained_model(ds_x), SPLITS)
    with pytest.warns(UserWarning, match="계획서와 다르다"):
        out = la.check_sampling(w, SPLITS, FOLD, "A")
    assert out["sampling_verified"] is False and out["sampling_signature"]["num_samples"] == {"s": 3, "p": 0, "o": 3}


def test_plan_sampling_passes_without_allow(ds_x):
    """X형 + 3/0/110, 허용 옵션 없음 → verified=True (학습 없이 빠른 확인; 실제 학습은 slow 테스트)."""
    w = la.LibKGEModel.from_model(_data.untrained_model(ds_x, allow_nonplan=False, negative_sampling=PLAN_NS),
                                  SPLITS)
    out = la.check_sampling(w, SPLITS, FOLD, "A")
    assert out["sampling_verified"] is True and out["nonplan_sampling"] == []
    assert out["sampling_signature"] == {"train_type": "negative_sampling", "inverse_mode": "X",
                                         "num_samples": {"s": 3, "p": 0, "o": 110},
                                         "filtering": {"s": False, "p": False, "o": False}}


def test_plan_config_rejects_nonplan_sampling():
    c = _plan_ok_config()
    c.set("model", "reciprocal_relations_model")
    with pytest.raises(ValueError, match="R형"):
        libkge_job.check_plan_config(c)
    c = _plan_ok_config()
    c.set("negative_sampling.num_samples.o", -1)  # LibKGE 기본값 → 3
    with pytest.raises(ValueError, match="num_samples"):
        libkge_job.check_plan_config(c)
    c.set("user.allow_nonplan_sampling", True, create=True)
    libkge_job.check_plan_config(c)


# L3: valid.last: true는 max_epochs와 상관없이 거부 (README 8절 5번 "필수")
def test_plan_config_requires_valid_last_false():
    c = _plan_ok_config()
    assert c.get("train.max_epochs") % 2 == 0
    c.set("valid.last", True)
    with pytest.raises(ValueError, match="valid.last"):
        libkge_job.check_plan_config(c)


# L1: 번호 순서가 다른 데이터 폴더 → 조용히 뒤섞이지 않고 에러
def _shuffled_copy(ds, out, seed=11):
    import random
    shutil.copytree(ds, out)
    lines = (out / "entity_ids.del").read_text(encoding="utf-8").splitlines()
    ext = [ln.split("\t", 1)[1] for ln in lines]
    perm = list(range(len(ext)))
    random.Random(seed).shuffle(perm)  # 새 번호 perm[i] ← 옛 번호 i
    new_ext = [None] * len(ext)
    for old, new in enumerate(perm):
        new_ext[new] = ext[old]
    (out / "entity_ids.del").write_text("".join(f"{i}\t{e}\n" for i, e in enumerate(new_ext)), encoding="utf-8")
    for name in ("train.del", "valid.del", "test.del"):
        rows = [ln.split("\t") for ln in (out / name).read_text(encoding="utf-8").splitlines() if ln]
        (out / name).write_text("".join(f"{perm[int(h)]}\t{r}\t{perm[int(t)]}\n" for h, r, t in rows),
                                encoding="utf-8")
    return out


def test_id_map_mismatch_detected(runs, tmp_path):
    import torch
    src = runs["main"] / f"checkpoint_{EPOCHS:05d}.pt"
    ck = torch.load(src, map_location="cpu")
    ck["config"].set("dataset.name", str(tmp_path / "moved_away"))
    moved = tmp_path / "moved.pt"
    torch.save(ck, moved)
    shuffled = _shuffled_copy(runs["ds"], tmp_path / "ds_shuffled")
    # 내용(학습 트리플)은 같아서 check_against_split은 통과했을 것: 번호표 대조만이 막는다
    with pytest.raises(ValueError, match="번호표가 학습 때와 다르다"):
        la.LibKGEModel(moved, SPLITS, dataset_dir=shuffled)
    # 같은 데이터 폴더 → 대조 통과
    with la.LibKGEModel(src, SPLITS) as w:
        assert w.id_map_verified is True
    # 번호표 기록이 없는 체크포인트(학습 전, libkge_job 없이 학습) → verified False
    with la.LibKGEModel(runs["main"] / "checkpoint_00000.pt", SPLITS) as w:
        assert w.id_map_verified is False


# 계획서 설정 그대로의 실제 학습 (허용 옵션 없이) — slow ------------------------------------------
@pytest.mark.slow
def test_plan_setting_training_end_to_end(ds_x, tmp_path):
    """X형 + num_samples 3/0/110 + 계획서 검증 설정, allow_nonplan_sampling 없이 2 에폭 학습(첫 검증까지).
    작은 dim·큰 batch로 줄였지만 학습 그래프는 fold 1 조건 A 전체라 수 분 걸린다."""
    cfg = tmp_path / "plan.yaml"
    cfg.write_text(_data.base_config(ds_x, False, 2, batch_size=8192, dim=8, num_samples="plan") +
                   PLAN_LINES.format(splits=SPLITS, fold=FOLD, condition="A"), encoding="utf-8")
    assert "allow_nonplan_sampling" not in cfg.read_text(encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(EVAL))
    run = tmp_path / "run"
    codes = _data.run_kge_parallel({"plan": (cfg, run, tmp_path / "plan.log")}, cwd=tmp_path, env=env, timeout=1800)
    assert codes["plan"] == 0, (tmp_path / "plan.log").read_text()[-3000:]
    (t,) = read_trace(run)
    assert t["epoch"] == 2 and t["sampling_verified"] is True

    la.evaluate_checkpoint(run / "checkpoint_best.pt", "distmult_plan", SPLITS, FOLD, "A", 0, "test", tmp_path / "out")
    meta = run_eval.read_meta(tmp_path / "out" / "distmult_plan" / "A" / "fold1_seed0_test.meta.json")
    assert meta["sampling_verified"] is True and meta["id_map_verified"] is True
    assert meta["sampling_check"]["nonplan_sampling"] == []
    assert meta["sampling_signature"]["inverse_mode"] == "X"
    assert meta["sampling_signature"]["num_samples"] == {"s": 3, "p": 0, "o": 110}
    print(f"\n[계획서 설정 학습] valid E1 {t['e1_mrr_micro_valid']:.4f}, test E1 {meta['summary']['E1']['mrr_micro']:.4f}")
