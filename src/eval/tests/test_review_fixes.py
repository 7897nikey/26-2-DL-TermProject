"""리뷰(eval_review.md) 지적 사항 회귀 테스트 — kge 없이 도는 것 (hetkg·libkge 모두).

M2 민감도 분석, M3 batch 건너뛰기 대조, L2 meta 없음, L4 assert 제거, 집계의 조건 간 샘플링 설정 대조.
LibKGE가 필요한 것(H1, M1, L1, L3)은 test_review_fixes_libkge.py.
"""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as ag  # noqa: E402
import batch  # noqa: E402
import records  # noqa: E402
import run_eval  # noqa: E402
import test_aggregate as ta  # noqa: E402  (가짜 결과 생성기 재사용)

SPLITS = EVAL.parents[1] / "splits"
needs_splits = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                  reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")

SIG = {"train_type": "negative_sampling", "inverse_mode": "X", "num_samples": {"s": 3, "p": 0, "o": 110},
       "filtering": {"s": False, "p": False, "o": False}}


# L4: 정확성 검사가 assert(python -O에서 사라짐)에 기대지 않는다 ------------------------------
def test_no_assert_statements_in_eval_code():
    offenders = []
    for path in sorted(EVAL.glob("*.py")):
        if path.name == "ranking.py":  # 기준 구현, 범위 밖
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assert):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"assert 문이 남아 있다 (python -O에서 사라진다): {offenders}"


def test_nan_scores_rejected_under_optimize():
    """python -O에서도 NaN 점수는 에러. 옛 코드는 assert라 -O에서 정답이 조용히 1등으로 기록됐다."""
    code = ("import sys, numpy as np; sys.path.insert(0, %r); import records\n"
            "task = {'queries': [(10, 20)], 'common': {10, 11, 20}, 'drugs_full': [10, 11], 'positives': {20: {10}}}\n"
            "meta = dict(model='m', condition='A', fold=1, seed=0, split='test')\n"
            "try:\n"
            "    recs = records.rank_queries(lambda d, c: np.array([[np.nan, 0.5]]), task, meta)\n"
            "    print('NO_ERROR', recs[0]['rank'])\n"
            "except ValueError as e:\n"
            "    print('VALUE_ERROR', e)\n" % str(EVAL))
    r = subprocess.run([sys.executable, "-O", "-B", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("VALUE_ERROR"), r.stdout


# L2: meta.json이 없으면 [집계 오류] + 종료 코드 2 ------------------------------------------------
def test_missing_meta_is_aggregate_error(tmp_path, capsys):
    d = tmp_path / "m" / "A"
    d.mkdir(parents=True)
    records.write_records(d / "fold1_seed0_test.tsv", [])
    code = ag.main(["--out-dir", str(tmp_path), "--model", "m", "--report", str(tmp_path / "r.md")])
    assert code == 2
    assert "[집계 오류]" in capsys.readouterr().err


def test_broken_meta_json_is_aggregate_error(tmp_path):
    d = tmp_path / "m" / "A"
    d.mkdir(parents=True)
    records.write_records(d / "fold1_seed0_test.tsv", [])
    (d / "fold1_seed0_test.meta.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ag.AggregateError, match="읽을 수 없다"):
        ag.load_runs(tmp_path, "m")


# M3: batch는 같은 체크포인트로 만든 결과만 건너뛴다 -----------------------------------------------
def _existing(tmp_path, ckpt_sha):
    out = tmp_path / "eval"
    path = run_eval.record_path(out, "distmult", "A", 1, 0, "test")
    path.parent.mkdir(parents=True)
    path.write_text("old\n", encoding="utf-8")
    meta = {"checkpoint_path": "/OLD/checkpoint_best.pt"}
    if ckpt_sha is not None:
        meta["checkpoint_sha256"] = ckpt_sha
    path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return out


def _runs(tmp_path, ckpt_name):
    runs = tmp_path / "runs.tsv"
    runs.write_text(f"checkpoint\tmodel\tcondition\tfold\tseed\n{ckpt_name}\tdistmult\tA\t1\t0\n", encoding="utf-8")
    return runs


def test_batch_skip_requires_same_checkpoint(tmp_path):
    ckpt = tmp_path / "new.pt"
    ckpt.write_bytes(b"new checkpoint bytes")
    sha_new = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    logs = []

    # 다른 체크포인트로 만든 결과 → 실패 (옛 코드: 건너뜀)
    out = _existing(tmp_path / "a", "0" * 64)
    res = batch.run_batch(_runs(tmp_path, "new.pt"), SPLITS, out, log=logs.append)
    assert res["skipped"] == [] and [ln for ln, _m in res["failed"]] == [2]
    assert "다른 체크포인트" in res["failed"][0][1] and "--overwrite" in res["failed"][0][1]

    # 같은 체크포인트 → 건너뜀
    out = _existing(tmp_path / "b", sha_new)
    res = batch.run_batch(_runs(tmp_path, "new.pt"), SPLITS, out, log=logs.append)
    assert res == {"done": [], "skipped": [2], "failed": []}

    # meta에 해시가 없음 → 실패
    out = _existing(tmp_path / "c", None)
    res = batch.run_batch(_runs(tmp_path, "new.pt"), SPLITS, out, log=logs.append)
    assert [ln for ln, _m in res["failed"]] == [2] and "checkpoint_sha256이 없어" in res["failed"][0][1]

    # 목록의 체크포인트가 없음 → 실패
    out = _existing(tmp_path / "d", sha_new)
    res = batch.run_batch(_runs(tmp_path, "does_not_exist.pt"), SPLITS, out, log=logs.append)
    assert [ln for ln, _m in res["failed"]] == [2] and "체크포인트가 없다" in res["failed"][0][1]


def test_batch_cli_exit_code_on_stale(tmp_path):
    ckpt = tmp_path / "new.pt"
    ckpt.write_bytes(b"x")
    out = _existing(tmp_path / "a", "0" * 64)
    r = subprocess.run([sys.executable, "-B", str(EVAL / "batch.py"), "--runs", str(_runs(tmp_path, "new.pt")),
                        "--splits-dir", str(SPLITS), "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and "건너뜀 0, 실패 1" in r.stdout, r.stdout + r.stderr


# 집계: 조건 간 음성 샘플링 설정(역관계 방식, num_samples, filtering)이 같아야 한다 ---------------------
def _with_sig(sig_fn):
    def meta_fn(cond, seed, fold, meta):
        sig = sig_fn(cond, seed, fold)
        meta = {k: v for k, v in meta.items() if k != "sampling_signature"}
        if sig is not None:
            meta["sampling_signature"] = sig
        return meta
    return meta_fn


@needs_splits
def test_sampling_signature_must_match(tmp_path):
    other = {**SIG, "num_samples": {"s": 3, "p": 0, "o": 3}}
    ta.make_fake(tmp_path, ta._const, meta_fn=_with_sig(lambda c, s, f: other if c == "B" else SIG))
    with pytest.raises(ag.AggregateError, match="음성 샘플링 설정"):
        ta.summarize(tmp_path)


@needs_splits
def test_sampling_signature_inverse_mode_must_match(tmp_path):
    r_form = {**SIG, "inverse_mode": "R"}
    ta.make_fake(tmp_path, ta._const, meta_fn=_with_sig(lambda c, s, f: r_form if c == "C" else SIG))
    with pytest.raises(ag.AggregateError, match="역관계 방식"):
        ta.summarize(tmp_path)


@needs_splits
def test_sampling_signature_partial_is_error(tmp_path):
    ta.make_fake(tmp_path, ta._const, meta_fn=_with_sig(lambda c, s, f: None if (c, f) == ("D", 3) else SIG))
    with pytest.raises(ag.AggregateError, match="일부 실행에만"):
        ta.summarize(tmp_path)


@needs_splits
def test_sampling_signature_same_ok_and_missing_warns(tmp_path):
    ta.make_fake(tmp_path / "same", ta._const, meta_fn=_with_sig(lambda c, s, f: SIG))
    out = ta.summarize(tmp_path / "same")
    assert not any("음성 샘플링 설정" in w for w in out["warnings"])
    ta.make_fake(tmp_path / "none", ta._const, signature=None)  # 기록 없음 (팀 PyTorch 학습 등) → 경고
    out = ta.summarize(tmp_path / "none")
    assert any("대조하지 못했다" in w for w in out["warnings"])


@needs_splits
def test_id_map_and_nonplan_warnings(tmp_path):
    def meta_fn(cond, seed, fold, meta):
        meta = {**meta, "sampling_signature": SIG}
        if cond == "A" and fold == 1:
            meta.update(id_map_verified=False, sampling_check={"nonplan_sampling": ["num_samples ..."]})
        return meta
    ta.make_fake(tmp_path, ta._const, meta_fn=meta_fn)
    w = ta.summarize(tmp_path)["warnings"]
    assert any("id_map_verified=false" in x for x in w)
    assert any("allow_nonplan_sampling" in x for x in w)


# M2: 민감도 분석 (주 판정 + seed t 구간) ---------------------------------------------------------
def test_t_quantile_reference_values():
    for df, ref in ((1, 12.7062047), (2, 4.30265273), (4, 2.77644511), (9, 2.26215716), (29, 2.04522964)):
        assert abs(ag.t_quantile(0.975, df) - ref) < 1e-6


def test_sensitivity_labels():
    tight = {"lo": 0.001, "hi": 0.02}
    # seed 값이 모두 양수이고 퍼짐이 작으면 t 구간도 0을 피한다 → 유지
    s = ag.sensitivity("I", tight, [0.010, 0.011, 0.012])
    assert (s["verdict"], s["label"]) == ("H1 지지", "유지") and s["t_interval"]["df"] == 2
    # 주 판정은 H1 지지지만 seed 값 퍼짐이 크면 t 구간이 0을 포함한다 → 불확정
    s = ag.sensitivity("I", tight, [0.0005, 0.02, 0.001])
    assert ag.verdict("I", tight, [0.0005, 0.02, 0.001]) == "H1 지지"
    assert (s["verdict"], s["label"]) == ("불확정", "불확정")
    # 반대 방향도 같은 규칙
    s = ag.sensitivity("dU", {"lo": -0.02, "hi": -0.001}, [-0.010, -0.011, -0.012])
    assert (s["verdict"], s["label"]) == ("반대 방향", "유지")
    # 주 판정이 불확정이면 민감도도 불확정
    assert ag.sensitivity("dT", {"lo": -0.01, "hi": 0.01}, [0.01, 0.02, 0.03])["label"] == "불확정"
    # seed 1개: t 구간이 없다 → 불확정
    assert ag.sensitivity("I", tight, [0.01])["label"] == "불확정"


@needs_splits
def test_report_has_sensitivity_column(tmp_path):
    rng = np.random.default_rng(0)
    eff = {(c, s): rng.normal(0, 0.001) for c in "ABCD" for s in (0, 1, 2)}
    ta.make_fake(tmp_path, lambda c, s, *_a: ta.CONST[c] + eff[(c, s)])
    out = ta.summarize(tmp_path)
    e1 = out["settings"]["E1"]
    assert set(e1["sensitivity"]) == set(e1["verdicts"]) == {"dU", "dT", "I"}
    for k, v in e1["sensitivity"].items():
        assert v["label"] in ("유지", "불확정")
        seed_vals = list(e1["seed_variation_micro"]["stats"][k]["values"].values())
        assert v == ag.sensitivity(k, e1["two_stage_bootstrap_micro"]["intervals"][k], seed_vals)
    ag.write_report(out, tmp_path / "r.md", tmp_path / "r.json")
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "| 판정 | 민감도 분석 |" in md and ag.SENSITIVITY_TEXT in md
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["settings"]["E1"]["sensitivity"]


@needs_splits
def test_preliminary_sensitivity_is_preliminary(tmp_path):
    ta.make_fake(tmp_path, ta._const, conditions=("A", "B"))
    out = ta.summarize(tmp_path, preliminary=True)
    assert out["settings"]["E1"]["sensitivity"]["dU"]["label"] == "예비"
