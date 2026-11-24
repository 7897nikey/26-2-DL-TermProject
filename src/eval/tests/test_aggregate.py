"""aggregate.py 테스트 (정답을 아는 가짜 데이터). 실행 (저장소 루트에서):
    /opt/anaconda3/envs/hetkg/bin/python -m pytest -p no:cacheprovider src/eval/tests -q
가짜 기록은 실제 splits의 fold별 test 쌍 구조(E1·E2 751 / E3 755)를 그대로 쓴다.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(1, str(EVAL.parent / "train"))
import aggregate as ag  # noqa: E402
import ranking  # noqa: E402
import records  # noqa: E402
import run_eval  # noqa: E402

SPLITS = EVAL.parents[1] / "splits"
MODEL = "fake"
pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")


def _structure():
    """fold -> {"E1": [(d, c)], "E2": [...], "E3": [...]} (실제 splits의 test 쌍)."""
    out = {}
    for k in range(1, 6):
        fd = SPLITS / f"fold{k}"
        common = ranking.read_ids(fd / "candidates_common.txt")
        e3 = [(d, c) for c, d in ranking.read_pairs(fd / "test.tsv")]
        e1 = [(d, c) for d, c in e3 if d in common and c in common]
        out[k] = {"E1": e1, "E2": e1, "E3": e3}
    return out


STRUCT = _structure() if (SPLITS / "manifest.json").exists() else None
SHA = hashlib.sha256((SPLITS / "manifest.json").read_bytes()).hexdigest() if STRUCT else None


FAKE_SIGNATURE = {"train_type": "negative_sampling", "inverse_mode": "X", "num_samples": {"s": 3, "p": 0, "o": 110},
                  "filtering": {"s": False, "p": False, "o": False}}


def make_fake(out_dir, rr_fn, conditions=("A", "B", "C", "D"), seeds=(0, 1, 2), meta_fn=None, records_fn=None,
              folds=(1, 2, 3, 4, 5), signature=FAKE_SIGNATURE):
    """rr_fn(cond, seed, fold, setting, disease, drug) -> rr 로 가짜 결과 파일을 만든다.
    signature: meta의 sampling_signature (None이면 넣지 않는다)."""
    for cond in conditions:
        for fold in folds:
            for seed in seeds:
                recs = []
                for st in ("E1", "E2", "E3"):
                    for d, c in STRUCT[fold][st]:
                        rr = float(rr_fn(cond, seed, fold, st, d, c))
                        recs.append({"model": MODEL, "condition": cond, "fold": fold, "seed": seed, "split": "test",
                                     "setting": st, "disease_id": d, "drug_id": c, "rank": 1.0 / rr, "rr": rr,
                                     "n_rivals": 1000, "n_higher": 0, "n_ties": 0})
                if records_fn:
                    recs = records_fn(cond, seed, fold, recs)
                path = run_eval.record_path(out_dir, MODEL, cond, fold, seed, "test")
                records.write_records(path, recs)
                meta = {"model_name": MODEL, "condition": cond, "fold": fold, "seed": seed, "split": "test",
                        "adapter_info": {"direction": "inverse", "relation_id": 30, "graph_variant": "keep",
                                         "zero_isolated": True, "n_isolated_compound": 14, "n_isolated_disease": 1},
                        "summary": records.summarize(recs) if recs else {}, "manifest_sha256": SHA,
                        "git_commit": "abc", "git_dirty": False}
                if signature is not None:
                    meta["sampling_signature"] = signature
                if meta_fn:
                    meta = meta_fn(cond, seed, fold, meta)
                path.with_suffix(".meta.json").write_text(json.dumps(run_eval._nan_to_none(meta)), encoding="utf-8")
    return out_dir


def summarize(out_dir, **kw):
    kw.setdefault("n_boot", 2000)
    return ag.summarize_model(out_dir, MODEL, splits_dir=SPLITS, **kw)


CONST = {"A": 0.2, "B": 0.3, "C": 0.25, "D": 0.27, "A_prime": 0.24}


def _const(cond, *_a):
    return CONST[cond]


# 1. 상수 rr ---------------------------------------------------------------
def test_constant_rr(tmp_path):
    s = summarize(make_fake(tmp_path, _const))
    assert s["n_test_pairs"] == 755 and s["q_outside_common"] == 4
    for st, n in (("E1", 751), ("E2", 751), ("E3", 755)):
        e = s["settings"][st]
        assert e["n_pairs"] == n and e["evaluated_ratio"] == n / 755
        c = e["contrasts_micro"]
        assert c["dU"] == pytest.approx(0.1, abs=1e-12) and c["dT"] == pytest.approx(0.02, abs=1e-12)
        assert c["I"] == pytest.approx(0.08, abs=1e-12)
        iv = e["bootstrap_micro"]["intervals"]["I"]
        assert iv["lo"] == pytest.approx(0.08, abs=1e-12) and iv["hi"] == pytest.approx(0.08, abs=1e-12)
        assert e["conditions"]["A"]["mrr_macro"] == pytest.approx(0.2, abs=1e-12)
        assert e["conditions"]["A"]["mean_rank"] == pytest.approx(5.0) and e["conditions"]["A"]["hits@10"] == 1.0
    assert s["warnings"] == []


# 2. 같은 재표집 -------------------------------------------------------------
def test_same_resampling_for_all_conditions(tmp_path):
    rng = np.random.default_rng(1)
    table = {}

    def rr_fn(cond, seed, fold, st, d, c):
        key = ("A" if cond == "B" else cond, seed, st if st == "E1" else "E23", d, c)  # B = A 그대로
        if key not in table:
            table[key] = rng.uniform(0.001, 1.0)
        return table[key]

    runs, _w = ag.load_runs(make_fake(tmp_path, rr_fn), MODEL)
    for st in ("E1", "E3"):
        oof = ag.out_of_fold(runs, st, SPLITS)
        boot = ag.bootstrap(oof, n_boot=10000, seed=0)
        du = boot["_samples"]["dU"]
        assert du.shape == (10000,) and np.all(du == 0.0)  # 같은 재표집이면 매번 정확히 0
        assert np.std(boot["_samples"]["dT"]) > 0          # 다른 대비는 실제로 흔들린다


# 3. 질병 단위 vs 쌍 단위 --------------------------------------------------------
def test_disease_level_wider_than_pair_level(tmp_path):
    e3_all = [p for k in STRUCT for p in STRUCT[k]["E3"]]
    counts_by_d = {}
    for d, _c in e3_all:
        counts_by_d[d] = counts_by_d.get(d, 0) + 1
    big = max(counts_by_d, key=counts_by_d.get)

    def rr_fn(cond, seed, fold, st, d, c):
        return 0.9 if d == big else 0.1

    runs, _w = ag.load_runs(make_fake(tmp_path, rr_fn, seeds=(0,)), MODEL)
    oof = ag.out_of_fold(runs, "E3", SPLITS)
    _ds, conds, S, n = ag.disease_sums(oof)
    B = 10000
    dis = ag.bootstrap_mrr(ag.bootstrap_counts(len(n), B, 0), S, n)[:, conds.index("A")]
    rr = oof["rr"]["A"]
    pair_counts = np.random.default_rng(0).multinomial(len(rr), [1 / len(rr)] * len(rr), size=B)
    with np.errstate(all="ignore"):  # aggregate.bootstrap_mrr 주석 참고 (Accelerate 가짜 경고)
        pair = pair_counts.astype(float) @ rr / len(rr)
    assert np.all(np.isfinite(pair))
    w_d = np.percentile(dis, 97.5) - np.percentile(dis, 2.5)
    w_p = np.percentile(pair, 97.5) - np.percentile(pair, 2.5)
    print(f"\n[질병 vs 쌍] 큰 질병 {big}: 쌍 {counts_by_d[big]}/{len(e3_all)}개, 질병 {len(n)}개 | "
          f"점추정 {rr.mean():.4f} | 질병 단위 sd {dis.std(ddof=1):.4f}, 95% 폭 {w_d:.4f} | "
          f"쌍 단위 sd {pair.std(ddof=1):.4f}, 95% 폭 {w_p:.4f} | 폭 비 {w_d / w_p:.2f}")
    assert w_d > w_p and dis.std() > pair.std()


# 4. 벡터화 = 단순 반복 ---------------------------------------------------------
def test_vectorized_equals_loop():
    rng = np.random.default_rng(5)
    diseases = [10, 11, 12, 13]
    pairs = [(d, 100 + j) for j, d in enumerate([10, 10, 10, 11, 12, 12, 13, 13, 13, 13])]
    oof = {"pairs": pairs, "rr": {"A": rng.uniform(0, 1, len(pairs)), "B": rng.uniform(0, 1, len(pairs))}}
    ds, conds, S, n = ag.disease_sums(oof)
    assert ds == diseases and list(n) == [3, 1, 2, 4]
    B, D = 200, len(ds)
    counts = ag.bootstrap_counts(D, B, seed=7)
    vec = ag.bootstrap_mrr(counts, S, n)

    # (1) 같은 rng로 한 번에 하나씩 뽑기 → 같은 횟수 행렬
    r = np.random.default_rng(7)
    one_by_one = np.stack([r.multinomial(D, [1 / D] * D) for _ in range(B)])
    np.testing.assert_array_equal(one_by_one, counts)
    # (2) 뽑힌 질병의 쌍을 횟수만큼 직접 늘어놓고 평균
    for b in range(B):
        for k, c in enumerate(conds):
            vals = [oof["rr"][c][j] for i, d in enumerate(ds) for _ in range(counts[b, i])
                    for j, p in enumerate(pairs) if p[0] == d]
            assert vec[b, k] == pytest.approx(np.mean(vals), abs=1e-12)
    # (3) 질병을 직접 뽑는 방식(rng.choice)도 횟수로 바꾸면 같은 공식
    r = np.random.default_rng(11)
    for _ in range(50):
        idx = r.choice(D, size=D, replace=True)
        cnt = np.bincount(idx, minlength=D)
        loop = np.mean([oof["rr"]["A"][j] for i in idx for j, p in enumerate(pairs) if p[0] == ds[i]])
        assert ag.bootstrap_mrr(cnt[None, :], S, n)[0, 0] == pytest.approx(loop, abs=1e-12)


# 5. A′ 분해 ---------------------------------------------------------------
def _random_table(seed):
    """쌍마다 고정된 무작위 rr (E2와 E3는 같은 값: 후보가 같으므로)."""
    rng, table = np.random.default_rng(seed), {}

    def rr_fn(cond, s, fold, st, d, c):
        key = (cond, s, "E1" if st == "E1" else "E23", d, c)
        if key not in table:
            table[key] = rng.uniform(0.01, 1.0)
        return table[key]
    return rr_fn


def test_aprime_decomposition(tmp_path):
    s = summarize(make_fake(tmp_path, _random_table(2), conditions=("A", "B", "C", "D", "A_prime")))
    for st, e in s["settings"].items():
        c = e["contrasts_micro"]
        assert c["Aprime_minus_A"] + c["B_minus_Aprime"] == pytest.approx(c["dU"], abs=1e-12)
        iv = e["bootstrap_micro"]["intervals"]
        assert {"Aprime_minus_A", "B_minus_Aprime"} <= set(iv)
    s = summarize(make_fake(tmp_path / "c", _const, conditions=("A", "B", "C", "D", "A_prime")))
    c = s["settings"]["E1"]["contrasts_micro"]
    assert c["Aprime_minus_A"] == pytest.approx(0.04, abs=1e-12) and c["B_minus_Aprime"] == pytest.approx(0.06,
                                                                                                         abs=1e-12)


# 6. seed 변동 -------------------------------------------------------------
def test_seed_variation(tmp_path):
    per_seed = {"A": (0.2, 0.21, 0.22), "B": (0.3, 0.33, 0.36), "C": (0.25, 0.25, 0.25), "D": (0.27, 0.26, 0.25)}
    s = summarize(make_fake(tmp_path, lambda cond, seed, *a: per_seed[cond][seed]))
    sv = s["settings"]["E1"]["seed_variation_micro"]["stats"]
    # 손 계산: I_s = (B−A) − (D−C) = 0.08, 0.11, 0.14 → 평균 0.11, 표준편차(ddof=1) 0.03
    assert [sv["I"]["values"][k] for k in ("0", "1", "2")] == pytest.approx([0.08, 0.11, 0.14], abs=1e-12)
    assert sv["I"]["mean"] == pytest.approx(0.11, abs=1e-12) and sv["I"]["sd"] == pytest.approx(0.03, abs=1e-12)
    assert sv["dU"]["values"]["2"] == pytest.approx(0.14, abs=1e-12)
    # seed 평균 rr로 만든 점추정 I = 0.11
    assert s["settings"]["E1"]["contrasts_micro"]["I"] == pytest.approx(0.11, abs=1e-12)


# 7. 가드 -----------------------------------------------------------------
def _expect_error(tmp_path, match, **kw):
    out = make_fake(tmp_path, _const, **kw)
    with pytest.raises(ag.AggregateError, match=match):
        summarize(out)
    return out


def test_guard_missing_fold(tmp_path):
    out = make_fake(tmp_path, _const)
    p = run_eval.record_path(out, MODEL, "C", 3, 1, "test")
    p.unlink()
    p.with_suffix(".meta.json").unlink()
    with pytest.raises(ag.AggregateError, match=r"조건 C seed 1: fold \[3\]가 없다"):
        summarize(out)


def test_guard_duplicate_pair(tmp_path):
    def dup(cond, seed, fold, recs):
        return recs + [recs[0]] if (cond, seed, fold) == ("A", 0, 2) else recs
    _expect_error(tmp_path, "두 번 나온다", records_fn=dup)


def test_guard_pair_set_mismatch(tmp_path):
    def drop(cond, seed, fold, recs):
        if (cond, seed, fold) == ("B", 1, 4):
            first_e1 = next(i for i, r in enumerate(recs) if r["setting"] == "E1")
            return recs[:first_e1] + recs[first_e1 + 1:]
        return recs
    _expect_error(tmp_path, "쌍 집합이 다르다", records_fn=drop)


def test_guard_seed_mismatch(tmp_path):
    out = make_fake(tmp_path, _const)
    make_fake(tmp_path, _const, conditions=("D",), seeds=(7,))
    with pytest.raises(ag.AggregateError, match="seed 집합이 다르다"):
        summarize(out)


def test_guard_manifest_sha(tmp_path):
    def bad(cond, seed, fold, meta):
        return dict(meta, manifest_sha256="0" * 64) if (cond, seed, fold) == ("C", 2, 5) else meta
    _expect_error(tmp_path, "manifest sha256", meta_fn=bad)


def test_guard_direction(tmp_path):
    def bad(cond, seed, fold, meta):
        if (cond, seed, fold) == ("D", 0, 1):
            meta = dict(meta, adapter_info=dict(meta["adapter_info"], direction="forward"))
        return meta
    _expect_error(tmp_path, "direction", meta_fn=bad)


def test_guard_meta_filename_mismatch(tmp_path):
    def bad(cond, seed, fold, meta):
        return dict(meta, fold=2) if (cond, seed, fold) == ("A", 0, 1) else meta
    _expect_error(tmp_path, "파일 이름과 meta가 다르다", meta_fn=bad)


def test_warnings_collected(tmp_path):
    def m(cond, seed, fold, meta):
        if (cond, seed, fold) == ("A", 0, 1):
            meta = dict(meta, git_commit="def", git_dirty=True, sampling_verified=False)
        return meta
    s = summarize(make_fake(tmp_path, _const, meta_fn=m))
    w = " ".join(s["warnings"])
    assert "git commit이 실행마다 다르다" in w and "git_dirty=true" in w and "sampling_verified=false" in w


# 8. E2·E3 일관성과 상한 ------------------------------------------------------
def test_e2_e3_inconsistent(tmp_path):
    def rr_fn(cond, seed, fold, st, d, c):
        return 0.5 if (st, cond, seed, fold) == ("E3", "A", 0, 1) and (d, c) == STRUCT[1]["E2"][0] else 0.2
    out = make_fake(tmp_path / "x", rr_fn)
    with pytest.raises(ag.AggregateError, match="E2와 E3 공통 쌍 1개"):
        summarize(out)


def test_e2_e3_bound(tmp_path):
    common = {p for k in STRUCT for p in STRUCT[k]["E2"]}

    def rr_fn(cond, seed, fold, st, d, c):
        return 0.6 if (d, c) in common else 0.05  # common 밖 4쌍만 0.05
    s = summarize(make_fake(tmp_path, rr_fn))
    e = s["e2_minus_e3"]
    assert e["q"] == 4 and e["bound"] == pytest.approx(4 / 755)
    # 손 계산: E2 = 0.6, E3 = (751·0.6 + 4·0.05)/755 → 차이 = 4·(0.6−0.05)/755
    assert e["diff_micro"]["A"] == pytest.approx(4 * 0.55 / 755, abs=1e-12)
    assert abs(e["diff_micro"]["A"]) <= e["bound"]


def test_report_files(tmp_path):
    s = summarize(make_fake(tmp_path / "r", _const, conditions=("A", "B", "C", "D", "A_prime")))
    ag.write_report(s, tmp_path / "rep.md", tmp_path / "rep.json")
    js = (tmp_path / "rep.json").read_text(encoding="utf-8")
    json.loads(js, parse_constant=lambda c: pytest.fail(c))
    md = (tmp_path / "rep.md").read_text(encoding="utf-8")
    assert md.startswith("# 집계 보고서") and md.index("## 경고") < md.index("## E1")
    assert "I = ΔU − ΔT" in md and "A′ − A" in md and "질병 표본 변동만 반영한다" in md


# 9. 끝까지 점검 (무작위 DummyModel) -------------------------------------------------
@pytest.fixture(scope="module")
def dummy_out(tmp_path_factory):
    """무작위 초기화 DummyModel로 4개 조건 × 5 fold × seed 3개 evaluate_model(test) (6단계 9번과 같은 데이터)."""
    torch = pytest.importorskip("torch")
    import adapter
    from dummy_model import DummyModel

    out = tmp_path_factory.mktemp("dummy") / "out"
    t0 = time.time()
    for ci, cond in enumerate(("A", "B", "C", "D")):
        for fold in range(1, 6):
            for seed in (0, 1, 2):
                torch.manual_seed(1000 * seed + 10 * fold + ci)
                model = adapter.EmbeddingDistMult(DummyModel(num_entities=47031, num_relations=46))
                run_eval.evaluate_model(model, "dummy", SPLITS, fold, cond, seed, "test", out)
    return out, time.time() - t0


def test_end_to_end_dummy(dummy_out, tmp_path):
    out, t_eval = dummy_out
    rep = tmp_path / "report.md"
    t1 = time.time()
    r = subprocess.run([sys.executable, str(EVAL / "aggregate.py"), "--out-dir", str(out),
                        "--model", "dummy", "--report", str(rep)], capture_output=True, text=True)
    t_agg = time.time() - t1
    assert r.returncode == 0, r.stderr[-2000:]
    md = rep.read_text(encoding="utf-8")
    js = json.loads(rep.with_suffix(".json").read_text(encoding="utf-8"))
    assert js["settings"]["E1"]["n_pairs"] == 751 and js["settings"]["E3"]["n_pairs"] == 755
    print(f"\n[끝까지 점검] evaluate_model 60회 {t_eval:.1f}s, CLI 집계 {t_agg:.1f}s\n" + "\n".join(md.splitlines()[:26]))


# 7단계: 판정 규칙 ---------------------------------------------------------------
def test_verdict_random_model_not_h1(dummy_out):
    out, _t = dummy_out
    s = ag.summarize_model(out, "dummy", splits_dir=SPLITS)
    e1 = s["settings"]["E1"]
    for k in ("dU", "dT", "I"):
        print(f"\n[무작위 판정] {k}: 점추정 {e1['contrasts_micro'][k]:.4f}, "
              f"질병 구간 [{e1['bootstrap_micro']['intervals'][k]['lo']:.4f}, "
              f"{e1['bootstrap_micro']['intervals'][k]['hi']:.4f}], "
              f"2단계 구간 [{e1['two_stage_bootstrap_micro']['intervals'][k]['lo']:.4f}, "
              f"{e1['two_stage_bootstrap_micro']['intervals'][k]['hi']:.4f}], "
              f"seed별 {[round(v, 4) for v in e1['seed_variation_micro']['stats'][k]['values'].values()]}, "
              f"판정 {e1['verdicts'][k]}")
    assert e1["verdicts"]["I"] != "H1 지지"
    # 판정은 2단계 구간 기준: 무작위 모델에서 세 대비 모두 불확정 (7단계 규칙은 ΔU를 "반대 방향"으로 잘못 판정했다)
    assert e1["verdicts"] == {"dU": "불확정", "dT": "불확정", "I": "불확정"}


def test_verdict_constant_is_h1(tmp_path):
    s = summarize(make_fake(tmp_path, _const))
    for st in ("E1", "E2", "E3"):
        assert s["settings"][st]["verdicts"] == {"I": "H1 지지", "dU": "양의 효과", "dT": "양의 효과"}


def test_verdict_mixed_seed_signs(tmp_path):
    # I_s = 0.05, 0.05, −0.01 → seed 평균 rr이 쌍마다 상수라 질병 구간은 [0.03, 0.03]로 0을 피하지만 불확정
    per_seed = {"A": (0.2, 0.2, 0.2), "B": (0.3, 0.3, 0.24), "C": (0.25, 0.25, 0.25), "D": (0.3, 0.3, 0.3)}
    s = summarize(make_fake(tmp_path, lambda cond, seed, *a: per_seed[cond][seed]))
    e1 = s["settings"]["E1"]
    assert e1["bootstrap_micro"]["intervals"]["I"]["lo"] == pytest.approx(0.03, abs=1e-12)
    assert e1["verdicts"]["I"] == "불확정"
    assert e1["verdicts"]["dU"] == "양의 효과"  # ΔU_s = 0.1, 0.1, 0.04 모두 > 0
    # 반대 방향
    s = summarize(make_fake(tmp_path / "neg", lambda cond, seed, *a: {"A": .3, "B": .2, "C": .25, "D": .27}[cond]))
    assert s["settings"]["E1"]["verdicts"] == {"I": "반대 방향", "dU": "반대 방향", "dT": "양의 효과"}


def test_two_stage_wider_with_seed_variation(tmp_path):
    rng = np.random.default_rng(3)
    base = {}
    offset = {"A": (0.0, 0.03, -0.02), "B": (0.05, -0.04, 0.02), "C": (0.0, 0.01, 0.0), "D": (0.02, -0.03, 0.04)}

    def rr_fn(cond, seed, fold, st, d, c):
        key = (cond, "E1" if st == "E1" else "E23", d, c)
        if key not in base:
            base[key] = rng.uniform(0.1, 0.8)
        return base[key] + offset[cond][seed]
    s = summarize(make_fake(tmp_path, rr_fn), n_boot=4000)
    for st in ("E1", "E3"):
        e = s["settings"][st]
        for k in ("dU", "dT", "I"):
            w1 = e["bootstrap_micro"]["intervals"][k]["hi"] - e["bootstrap_micro"]["intervals"][k]["lo"]
            w2 = e["two_stage_bootstrap_micro"]["intervals"][k]["hi"] - e["two_stage_bootstrap_micro"]["intervals"][k]["lo"]
            if (st, k) == ("E1", "I"):
                print(f"\n[2단계 폭] I: 질병 단독 {w1:.4f}, 2단계 {w2:.4f}")
            assert w2 >= w1


def test_two_stage_vectorized_equals_loop():
    rng = np.random.default_rng(9)
    pairs = [(d, 100 + j) for j, d in enumerate([10, 10, 11, 12, 12, 12, 13])]
    seeds = (0, 1, 2)
    rr_by_seed = {c: {s: rng.uniform(0, 1, len(pairs)) for s in seeds} for c in ("A", "B")}
    oof = {"pairs": pairs, "rr_by_seed": rr_by_seed,
           "rr": {c: np.mean(np.stack(list(v.values())), axis=0) for c, v in rr_by_seed.items()}}
    boot = ag.two_stage_bootstrap(oof, n_boot=300, seed=4)
    w, cnt = ag.two_stage_draws(3, 4, 300, seed=4)
    diseases = [10, 11, 12, 13]
    for b in range(300):
        vals = {}
        for c in ("A", "B"):
            rr_b = sum(w[b, i] * rr_by_seed[c][s] for i, s in enumerate(seeds)) / 3  # 뽑힌 seed 가중 평균
            vals[c] = np.mean([rr_b[j] for i, d in enumerate(diseases) for _ in range(cnt[b, i])
                               for j, p in enumerate(pairs) if p[0] == d])
        assert boot["_samples"]["dU"][b] == pytest.approx(vals["B"] - vals["A"], abs=1e-12)
    # seed 뽑기·질병 뽑기 모두 한 번에 하나씩 뽑은 것과 같은 순서의 난수 (rng 하나, seed 먼저)
    r = np.random.default_rng(4)
    np.testing.assert_array_equal(np.stack([r.multinomial(3, [1 / 3] * 3) for _ in range(300)]), w)


# 7단계: 예비 집계 ---------------------------------------------------------------
def test_preliminary(tmp_path):
    out = make_fake(tmp_path, _const, conditions=("A", "B"), folds=(1, 2))
    with pytest.raises(ag.AggregateError, match="조건이 없다"):
        summarize(out)
    s = summarize(out, preliminary=True)
    assert s["preliminary"] and s["folds"] == [1, 2] and s["conditions"] == ["A", "B"]
    e1 = s["settings"]["E1"]
    assert set(e1["contrasts_micro"]) == {"dU"} and e1["verdicts"] == {"dU": "예비"}
    assert e1["n_pairs"] == 151 + 149 and s["settings"]["E3"]["n_pairs"] == 302
    assert s["e2_minus_e3"]["q"] == 2
    ag.write_report(s, tmp_path / "p.md", tmp_path / "p.json")
    md = (tmp_path / "p.md").read_text(encoding="utf-8")
    assert md.splitlines()[2] == "**예비 결과: 조건 A, B, fold 1, 2. 최종 판정에 쓰지 않는다**"
    assert "| 예비 |" in md

    # fold 일부여도 조건·seed마다 fold 집합은 같아야 한다
    make_fake(tmp_path, _const, conditions=("C",), folds=(1,))
    with pytest.raises(ag.AggregateError, match="fold 집합이 다르다"):
        summarize(out, preliminary=True)


def test_full_requires_all_folds_without_flag(tmp_path):
    out = make_fake(tmp_path, _const, folds=(1, 2, 3, 4))
    with pytest.raises(ag.AggregateError, match=r"fold \[5\]가 없다"):
        summarize(out)
    assert summarize(out, preliminary=True)["settings"]["E1"]["verdicts"]["I"] == "예비"


def test_cli_error_message(tmp_path):
    out = make_fake(tmp_path, _const, conditions=("A", "B"), folds=(1,))
    r = subprocess.run([sys.executable, str(EVAL / "aggregate.py"), "--out-dir", str(out), "--model", MODEL,
                        "--report", str(tmp_path / "r.md"), "--n-boot", "200"], capture_output=True, text=True)
    assert r.returncode == 2 and "[집계 오류] 조건이 없다" in r.stderr and "Traceback" not in r.stderr
    r = subprocess.run([sys.executable, str(EVAL / "aggregate.py"), "--out-dir", str(out), "--model", MODEL,
                        "--report", str(tmp_path / "r.md"), "--n-boot", "200", "--preliminary"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and (tmp_path / "r.md").exists()
