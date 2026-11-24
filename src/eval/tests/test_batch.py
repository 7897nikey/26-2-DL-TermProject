"""batch.py(일괄 평가)와 libkge_dataset.py 테스트. libkge 환경에서 실행 (kge 없으면 skip).

준비: libkge_dataset.build로 fold 1 조건 A(이름형 id)·B(정수형 id) 데이터셋을 만들고 1 에폭씩 동시에 학습.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip("kge")

import _libkge_data as _data  # noqa: E402

EVAL = _data.EVAL
SPLITS = _data.SPLITS
sys.path.insert(0, str(EVAL))
import batch  # noqa: E402
import libkge_dataset  # noqa: E402
import records  # noqa: E402
import run_eval  # noqa: E402

pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch")
    counts = {"A": libkge_dataset.build(SPLITS, 1, "A", root / "data" / "fold1-A", id_format="name"),
              "B": libkge_dataset.build(SPLITS, 1, "B", root / "data" / "fold1-B", id_format="index")}
    spec = {}
    for cond in ("A", "B"):
        cfg = root / f"{cond}.yaml"
        cfg.write_text(_data.base_config(root / "data" / f"fold1-{cond}", False, 1) +  # 기본 X형 데이터 + 일반 모델
                       "valid.every: 0\ntrain.checkpoint.every: 1\n" + _data.ALLOW_NONPLAN_LINE, encoding="utf-8")
        spec[cond] = (cfg, root / f"run_{cond}", root / f"{cond}.log")
    codes = _data.run_kge_parallel(spec, cwd=root)
    for cond, code in codes.items():
        assert code == 0, (root / f"{cond}.log").read_text()[-2000:]
    return root, counts


def write_runs(path, lines):
    path.write_text("checkpoint\tmodel\tcondition\tfold\tseed\n" + "".join("\t".join(map(str, ln)) + "\n"
                                                                         for ln in lines), encoding="utf-8")


def test_dataset_counts(ckpts):
    _root, counts = ckpts
    keep = len(_data.rows(SPLITS / "fold1" / "keep" / "train.tsv"))
    remove = len(_data.rows(SPLITS / "fold1" / "remove" / "train.tsv"))
    # 기본은 X형(계획서 5절): 정방향 + 역관계 트리플
    assert counts["A"]["train"] == 2 * keep and counts["B"]["train"] == 2 * remove
    rel_ext = [ln.split("\t")[1] for ln in (_root / "data" / "fold1-A" / "relation_ids.del").read_text(
        encoding="utf-8").splitlines()]
    assert len(rel_ext) == 46 and "CtD_inv" in rel_ext
    assert (counts["A"]["valid"], counts["A"]["valid_dropped"]) == (151, 0)
    # remove에서는 유전자 제거로 고립된 약물이 낀 valid 쌍 2개가 LibKGE valid.del에서 빠진다
    assert (counts["B"]["valid"], counts["B"]["valid_dropped"], counts["B"]["test_dropped"]) == (149, 2, 0)
    with pytest.raises(FileExistsError):
        libkge_dataset.build(SPLITS, 1, "A", _root / "data" / "fold1-A")


def test_batch_run_skip_and_failure(ckpts):
    root, _c = ckpts
    runs = root / "runs.tsv"
    write_runs(runs, [("run_A/checkpoint_00001.pt", "distmult", "A", 1, 0),
                      ("run_B/checkpoint_00001.pt", "distmult", "B", 1, 0),
                      ("run_A/checkpoint_00001.pt", "distmult", "B", 1, 1)])  # A 체크포인트를 B로 잘못 적음
    out = root / "results"
    logs = []
    res = batch.run_batch(runs, SPLITS, out, log=logs.append)
    assert res["done"] == [2, 3] and res["skipped"] == []
    assert [ln for ln, _m in res["failed"]] == [4] and "학습 그래프와 맞지 않는다" in res["failed"][0][1]
    made = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert made == ["distmult/A/fold1_seed0_test.meta.json", "distmult/A/fold1_seed0_test.tsv",
                    "distmult/B/fold1_seed0_test.meta.json", "distmult/B/fold1_seed0_test.tsv"]
    meta_b = run_eval.read_meta(out / "distmult" / "B" / "fold1_seed0_test.meta.json")
    assert meta_b["sampling_verified"] is False  # num_samples 10 (계획서 밖, allow_nonplan_sampling)
    assert meta_b["sampling_signature"]["inverse_mode"] == "X" and meta_b["libkge_check"]["entity_id_format"] == "index"
    assert meta_b["adapter_info"]["graph_variant"] == "remove"
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.tsv")}

    # 재실행 (CLI): 둘은 건너뛰고, 잘못된 줄은 다시 실패 → 종료 코드 1
    r = subprocess.run([sys.executable, str(EVAL / "batch.py"), "--runs", str(runs), "--splits-dir", str(SPLITS),
                        "--out-dir", str(out)], capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]
    assert "완료 0, 건너뜀 2, 실패 1" in r.stdout and "4번 줄:" in r.stdout
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*.tsv")} == before
    print("\n[일괄 평가 재실행 출력]\n" + "\n".join(ln for ln in r.stdout.splitlines() if ln.startswith(("[", "완료", "실패", "  "))))

    # --overwrite: 다시 평가, 결과는 같다
    res = batch.run_batch(runs, SPLITS, out, overwrite=True, log=logs.append)
    assert res["done"] == [2, 3] and [ln for ln, _m in res["failed"]] == [4]
    assert records.read_records(out / "distmult" / "A" / "fold1_seed0_test.tsv")


@pytest.mark.parametrize("lines, match", [
    ([("x.pt", "m", "A", 1, 0), ("y.pt", "m", "A", 1, 0)], "중복"),
    ([("x.pt", "m", "E", 1, 0)], "모르는 조건"),
    ([("x.pt", "m", "A", 6, 0)], "1~5가 아니다"),
    ([("x.pt", "m", "A", "one", 0)], "정수여야"),
])
def test_runs_file_errors(tmp_path, lines, match):
    runs = tmp_path / "runs.tsv"
    write_runs(runs, lines)
    with pytest.raises(batch.RunsFileError, match=match):
        batch.run_batch(runs, SPLITS, tmp_path / "out")
    assert not (tmp_path / "out").exists()  # 아무것도 실행하지 않았다
    r = subprocess.run([sys.executable, str(EVAL / "batch.py"), "--runs", str(runs), "--splits-dir", str(SPLITS),
                        "--out-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert r.returncode == 2 and "목록 오류" in r.stderr


def test_runs_file_header(tmp_path):
    runs = tmp_path / "runs.tsv"
    runs.write_text("checkpoint\tmodel\tcond\tfold\tseed\n", encoding="utf-8")
    with pytest.raises(batch.RunsFileError, match="헤더"):
        batch.read_runs(runs)
    runs.write_text("checkpoint\tmodel\tcondition\tfold\tseed\tdataset_dir\nc.pt\tm\tB\t2\t1\tdata/x\n",
                    encoding="utf-8")
    (row,) = batch.read_runs(runs)
    assert row["checkpoint"] == str(tmp_path / "c.pt") and row["dataset_dir"] == str(tmp_path / "data" / "x")
    assert (row["condition"], row["fold"], row["seed"], row["line"]) == ("B", 2, 1, 2)
