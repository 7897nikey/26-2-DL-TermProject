"""libkge_adapter.py 테스트. libkge 환경에서 실행 (저장소 루트에서):
    /opt/anaconda3/envs/libkge/bin/python -m pytest -p no:cacheprovider src/eval/tests -q
kge가 없으면(hetkg 환경) 이 파일만 skip. splits/ fold 1이 필요하다.

준비(세션당 한 번): 임시 폴더에 LibKGE 데이터셋 4개를 만들고 `kge start`로 작은 DistMult를 동시에 학습한다.
- dsR  : 조건 A(keep) 정방향, 외부 id = 우리 정수 번호, reciprocal_relations_model(distmult), 5 에폭
- dsX  : 조건 A + 역관계를 "<이름>_inv" 관계로 추가, 외부 id = 이름, 일반 distmult, 1 에폭
- plain: dsR 데이터 + 일반 distmult (역관계 없음), 1 에폭
- leak : dsR + fold 1 valid CtD 쌍 하나를 학습에 끼움, reciprocal, 1 에폭
LibKGE 내부 번호 순서는 고정 seed로 우리 번호와 다르게 섞는다.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("kge")

EVAL = Path(__file__).resolve().parents[1]
REPO = EVAL.parents[1]
sys.path.insert(0, str(EVAL))
import adapter  # noqa: E402
import libkge_adapter as la  # noqa: E402
import ranking  # noqa: E402
import records  # noqa: E402
import run_eval  # noqa: E402

SPLITS = REPO / "splits"
FOLD = 1
CTD, N_REL = 7, 23
EPOCHS_R = 5
TRAIN_CFG = {"batch_size": 4096, "lr": 0.5, "dim": 32, "num_samples": 10}

pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")


def _rows(path):
    return [list(map(int, r)) for r in ranking.read_tsv(path)]


def build_dataset(out, fmt, with_inverse, extra_train=(), seed=0):
    """splits fold 1 조건 A → LibKGE 데이터 폴더. fmt: "index"(우리 정수 번호) | "name"."""
    out.mkdir(parents=True)
    fd = SPLITS / f"fold{FOLD}"
    train = _rows(fd / "keep" / "train.tsv") + [list(t) for t in extra_train]
    ent_name = {int(i): n for i, n, _k in ranking.read_tsv(SPLITS / "entities.tsv")}
    rel_name = {int(i): n for i, n in ranking.read_tsv(SPLITS / "relations.tsv")}

    ents = sorted({x for h, _r, t in train for x in (h, t)})
    rels = list(range(N_REL)) + (list(range(N_REL, 2 * N_REL)) if with_inverse else [])
    rng = random.Random(seed)
    rng.shuffle(ents)
    rng.shuffle(rels)
    e2l = {e: i for i, e in enumerate(ents)}
    r2l = {r: i for i, r in enumerate(rels)}

    def ext_e(e):
        return str(e) if fmt == "index" else ent_name[e]

    def ext_r(r):
        base = r % N_REL
        b = str(base) if fmt == "index" else rel_name[base]
        return b if r < N_REL else b + "_inv"

    with open(out / "entity_ids.del", "w", encoding="utf-8") as f:
        f.writelines(f"{i}\t{ext_e(e)}\n" for i, e in enumerate(ents))
    with open(out / "relation_ids.del", "w", encoding="utf-8") as f:
        f.writelines(f"{i}\t{ext_r(r)}\n" for i, r in enumerate(rels))

    def write(name, trs):
        with open(out / name, "w", encoding="utf-8") as f:
            f.writelines(f"{e2l[h]}\t{r2l[r]}\t{e2l[t]}\n" for h, r, t in trs)

    if with_inverse:
        train = train + [[t, r + N_REL, h] for h, r, t in train]
    write("train.del", train)
    write("valid.del", _rows(fd / "valid.tsv"))
    write("test.del", _rows(fd / "test.tsv"))
    subprocess.run([sys.executable, str(REPO / "src" / "replication" / "make_dataset_yaml.py"), str(out)],
                   check=True, capture_output=True)  # 수정 금지 스크립트, 호출만
    assert ents != sorted(ents)  # 일부러 다른 순서
    return out


def write_config(path, dataset_dir, reciprocal, epochs):
    model = ("model: reciprocal_relations_model\nreciprocal_relations_model.base_model.type: distmult\n"
             if reciprocal else "model: distmult\n")
    c = TRAIN_CFG
    path.write_text(
        "job.type: train\njob.device: cpu\n"
        f"dataset.name: {dataset_dir}\n"  # 절대경로: LibKGE가 os.path.join(kge/data, name)으로 찾으므로 그대로 쓰인다
        "dataset.pickle: False\n" + model +
        "random_seed: {default: 0, python: 0, torch: 0, numpy: 0}\n"
        f"train: {{type: negative_sampling, max_epochs: {epochs}, batch_size: {c['batch_size']}, "
        f"optimizer: {{default: {{type: Adagrad, args: {{lr: {c['lr']}}}}}}}, checkpoint: {{every: 1}}}}\n"
        "valid.every: 0\n"
        f"negative_sampling: {{num_samples: {{s: {c['num_samples']}, o: {c['num_samples']}}}}}\n"
        f"lookup_embedder: {{dim: {c['dim']}}}\n", encoding="utf-8")


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("libkge")
    valid_pair = _rows(SPLITS / f"fold{FOLD}" / "valid.tsv")[0]
    ds = {"R": build_dataset(root / "dsR", "index", False),
          "X": build_dataset(root / "dsX", "name", True, seed=1),
          "leak": build_dataset(root / "dsLeak", "index", False, extra_train=[valid_pair], seed=2)}
    jobs = {"R": (ds["R"], True, EPOCHS_R), "X": (ds["X"], False, 1),
            "plain": (ds["R"], False, 1), "leak": (ds["leak"], True, 1)}
    procs = {}
    for name, (d, recip, ep) in jobs.items():
        cfg = root / f"{name}.yaml"
        write_config(cfg, d, recip, ep)
        log = open(root / f"{name}.log", "w")
        procs[name] = (subprocess.Popen([sys.executable, "-m", "kge.cli", "start", str(cfg), "--folder",
                                         str(root / f"run_{name}")], cwd=root, stdout=log,
                                        stderr=subprocess.STDOUT), log)
    for name, (p, log) in procs.items():
        p.wait()
        log.close()
        assert p.returncode == 0, (root / f"{name}.log").read_text()[-2000:]
    out = {name: root / f"run_{name}" for name in jobs}
    out["epochs"] = {name: ep for name, (_d, _r, ep) in jobs.items()}
    out["valid_pair"] = valid_pair
    out["root"] = root
    return out


def last_ckpt(run, epochs):
    return run / f"checkpoint_{epochs:05d}.pt"


@pytest.fixture(scope="session")
def models(runs):
    return {name: la.LibKGEModel(last_ckpt(runs[name], runs["epochs"][name]), SPLITS)
            for name in ("R", "X", "plain", "leak")}


def queries():
    task = ranking.load_task(SPLITS, FOLD, "test")
    return task, sorted({d for _c, d in task["queries"]}), task["drugs_full"]


# 1. 원본 대조 --------------------------------------------------------------
@pytest.mark.parametrize("kind", ["R", "X"])
def test_scores_match_libkge(models, kind):
    import torch
    w = models[kind]
    _task, diseases, drugs = queries()
    ours = adapter.make_score_fn(w, SPLITS, FOLD, "A", zero_isolated=False)[0](diseases, drugs)

    our2lib = {o: lib for lib, o in enumerate(w.lib_to_our_entity.tolist())}
    d_lib = torch.tensor([our2lib[d] for d in diseases])
    with torch.no_grad():
        if kind == "R":
            ref = w.kge.score_po(torch.full_like(d_lib, w.lib_rel_of[CTD]), d_lib)
        else:
            ref = w.kge.score_sp(d_lib, torch.full_like(d_lib, w.lib_rel_of[CTD + N_REL]))
    ref = ref.numpy().astype(np.float64)

    present = [j for j, c in enumerate(drugs) if c in our2lib]
    missing = [j for j, c in enumerate(drugs) if c not in our2lib]
    assert len(present) == 1538 and len(missing) == 14
    err = float(np.abs(ours[:, present] - ref[:, [our2lib[drugs[j]] for j in present]]).max())
    print(f"\n[{kind}형] 원본 대조 최대 절대 오차 {err:.3g}")
    assert err <= 1e-5
    assert np.all(ours[:, missing] == 0.0)  # LibKGE 데이터에 없는 개체 = 0 행


# 2. 번호 판별 --------------------------------------------------------------
def test_id_format_detection(models):
    assert (models["R"].entity_id_format, models["R"].relation_id_format) == ("index", "index")
    assert (models["X"].entity_id_format, models["X"].relation_id_format) == ("name", "name")
    assert (models["R"].inverse_mode, models["X"].inverse_mode, models["plain"].inverse_mode) == ("R", "X", "none")
    assert models["X"].inverse_suffix == "_inv"
    assert (models["R"].num_relations, models["X"].num_relations, models["plain"].num_relations) == (46, 46, 23)
    connected = ranking.read_ids(SPLITS / f"fold{FOLD}" / "keep" / "neg_pool_U.txt")
    assert len(models["R"].missing_entities) == 47031 - len(connected)


def test_id_format_mixed_or_unknown():
    names = {"Compound::DB00945": 5, "Disease::DOID:1": 6}
    assert la.detect_id_format(["3", "0"], names, 10, "개체") == ("index", [3, 0])
    assert la.detect_id_format(["Disease::DOID:1"], names, 10, "개체") == ("name", [6])
    for bad in (["0", "Compound::DB00945"], ["Gene::1"], ["07"], ["10"]):
        with pytest.raises(ValueError):
            la.detect_id_format(bad, names, 10, "개체")
    with pytest.raises(ValueError):
        la.detect_id_format(["1", "1"], names, 10, "개체")  # 중복


def test_inverse_suffix_not_found():
    base = {"CtD": 7, "CrC": 6}
    with pytest.raises(ValueError, match="CtD"):
        la._match_inverse(["CtD__r", "CrC__r"], base, "auto", 7)
    assert la._match_inverse(["CtD__r", "CrC__r"], base, "__r", 7)[0] == "__r"


# 3. 학습 그래프 대조 ----------------------------------------------------------
def test_check_against_split(models, runs):
    r = la.check_against_split(models["R"], SPLITS, FOLD, "A")
    x = la.check_against_split(models["X"], SPLITS, FOLD, "A")
    n = len(_rows(SPLITS / f"fold{FOLD}" / "keep" / "train.tsv"))
    assert (r["inverse_mode"], r["n_train_forward"], r["n_train_inverse"]) == ("R", n, 0)
    assert (x["inverse_mode"], x["n_train_forward"], x["n_train_inverse"]) == ("X", n, n)
    assert r["n_missing_entities"] == x["n_missing_entities"] > 0

    with pytest.raises(ValueError, match="B"):
        la.check_against_split(models["R"], SPLITS, FOLD, "B")
    with pytest.raises(ValueError, match="valid/test CtD 쌍이 1개"):
        la.check_against_split(models["leak"], SPLITS, FOLD, "A")


# 4. 역관계 가드 -------------------------------------------------------------
def test_plain_model_guard(models, runs, tmp_path):
    with pytest.raises(ValueError, match="계획서 5절"):
        run_eval.validate(models["plain"], SPLITS, FOLD, "A")
    with pytest.raises(ValueError, match="계획서 5절"):
        la.evaluate_checkpoint(last_ckpt(runs["plain"], 1), "plain", SPLITS, FOLD, "A", 0, "test", tmp_path)
    assert not list(tmp_path.rglob("*.tsv"))


# 5. 학습 반영 ---------------------------------------------------------------
def test_training_improves(runs):
    before, s0 = run_eval.validate(la.LibKGEModel(runs["R"] / "checkpoint_00000.pt", SPLITS), SPLITS, FOLD, "A")
    after, s1 = run_eval.validate(la.LibKGEModel(last_ckpt(runs["R"], EPOCHS_R), SPLITS), SPLITS, FOLD, "A")
    print(f"\n[R형] 학습 전 E1 {before:.4f} {({k: round(v['mrr_micro'], 4) for k, v in s0.items()})}"
          f"\n[R형] 학습 후 E1 {after:.4f} {({k: round(v['mrr_micro'], 4) for k, v in s1.items()})}")
    assert after > before


# 6. 연결 점검 ---------------------------------------------------------------
def test_evaluate_checkpoint(runs, tmp_path):
    ckpt = last_ckpt(runs["R"], EPOCHS_R)
    summary = la.evaluate_checkpoint(ckpt, "distmult_libkge", SPLITS, FOLD, "A", 0, "test", tmp_path)
    tsv = tmp_path / "distmult_libkge" / "A" / "fold1_seed0_test.tsv"
    meta_path = tsv.with_suffix(".meta.json")
    meta = run_eval.read_meta(meta_path)
    assert records.summarize(records.read_records(tsv)) == summary == meta["summary"]
    assert set(meta) == set(run_eval.META_KEYS) | {"checkpoint_path", "checkpoint_sha256", "libkge_model",
                                                    "libkge_check"}
    assert meta["checkpoint_path"] == str(ckpt.resolve())
    assert meta["libkge_model"] == "reciprocal_relations_model(distmult)"
    assert meta["libkge_check"]["inverse_mode"] == "R" and meta["libkge_check"]["entity_id_format"] == "index"
    assert meta["adapter_info"]["relation_id"] == CTD + N_REL
    assert tsv.read_text(encoding="utf-8").splitlines()[0].split("\t") == list(records.FIELDS)
    json.loads(meta_path.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    print("\n[R형] test 요약", {k: (v["n"], round(v["mrr_micro"], 4)) for k, v in summary.items()})
