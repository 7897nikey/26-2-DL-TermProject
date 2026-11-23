"""판정 규칙의 거짓 판정률·검출률 시뮬레이션 (모델 없이 합성 데이터). 실행 (저장소 루트에서):
    /opt/anaconda3/envs/hetkg/bin/python -m pytest -p no:cacheprovider src/eval/tests/test_decision_rule.py -q -s

합성 데이터: 실제 fold 구조의 E1 쌍(751개, 질병 77개)을 쓰고
    rr[쌍, 조건, seed] = clip(기본값[쌍] + 학습 잡음[조건, seed, 질병] + 쌍 잡음[쌍, 조건, seed], 0, 1)
학습 잡음은 같은 조건·seed·질병이면 같은 값(질병 단위로 상관)이다. 크기는 seed별 ΔU 표준편차가
6단계 9번(무작위 DummyModel)의 약 0.0015가 되도록 맞춘다.

세 규칙 (불확정이 아닌 판정 = "판정"):
  (a) 질병 bootstrap 구간만
  (b) 질병 구간 + seed 부호 일치 (7단계 규칙)
  (c) seed·질병 2단계 구간 + seed 부호 일치 (현재 aggregate.verdict)
시뮬레이션 1회가 약 0.01초라 기본 실행에서도 200회씩 돈다.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import aggregate as ag  # noqa: E402
import ranking  # noqa: E402

SPLITS = EVAL.parents[1] / "splits"
pytestmark = pytest.mark.skipif(not (SPLITS / "manifest.json").exists(),
                                reason="splits/ 없음: python src/dataprep/make_splits.py 먼저 실행")

N_SIMS = 200
N_BOOT = 2000
SEEDS = (0, 1, 2)
TARGET_SEED_SD = 0.0015   # 6단계 9번 무작위 모델의 seed별 ΔU 표준편차 크기
CONTRASTS = ("dU", "dT", "I")
RULES = ("a", "b", "c")


def e1_pairs():
    pairs = []
    for k in range(1, 6):
        fd = SPLITS / f"fold{k}"
        common = ranking.read_ids(fd / "candidates_common.txt")
        pairs += [(d, c) for c, d in ranking.read_pairs(fd / "test.tsv") if c in common and d in common]
    return sorted(pairs)


PAIRS = e1_pairs() if (SPLITS / "manifest.json").exists() else []


def noise_scale(pairs):
    """seed별 ΔU의 표준편차가 TARGET_SEED_SD가 되는 학습 잡음 σ_t (쌍 잡음 σ_p = σ_t).
    ΔU_s = Σ_d w_d (t_B − t_A) + 쌍 잡음 평균 → 분산 = 2σ_t²(Σ w_d²) + 2σ_p²/N."""
    _ds, counts = np.unique([d for d, _c in pairs], return_counts=True)
    w = counts / counts.sum()
    return TARGET_SEED_SD / np.sqrt(2 * ((w ** 2).sum() + 1 / len(pairs)))


def simulate(rng, sigma, delta_b=0.0, pairs=PAIRS):
    """합성 oof. 조건 B에만 +delta_b (효과 있음)."""
    ds = sorted({d for d, _c in pairs})
    didx = np.array([ds.index(d) for d, _c in pairs])
    base = rng.uniform(0.05, 0.5, len(pairs))
    rr_by_seed = {}
    for cond in ("A", "B", "C", "D"):
        rr_by_seed[cond] = {}
        for s in SEEDS:
            train = rng.normal(0, sigma, len(ds))[didx]
            pair = rng.normal(0, sigma, len(pairs))
            rr = base + train + pair + (delta_b if cond == "B" else 0.0)
            rr_by_seed[cond][s] = np.clip(rr, 0.0, 1.0)
    rr = {c: np.mean(np.stack([v[s] for s in SEEDS]), axis=0) for c, v in rr_by_seed.items()}
    return {"pairs": pairs, "rr": rr, "rr_by_seed": rr_by_seed}


def judge(oof, boot_seed):
    """{규칙: {대비: "+"|"-"|"0"}} 와 seed별 값."""
    d_iv = ag.bootstrap(oof, n_boot=N_BOOT, seed=boot_seed)["intervals"]
    t_iv = ag.two_stage_bootstrap(oof, n_boot=N_BOOT, seed=boot_seed)["intervals"]
    sv = ag.seed_variation(oof)["stats"]
    out = {r: {} for r in RULES}
    for k in CONTRASTS:
        seeds = list(sv[k]["values"].values())
        lo, hi = d_iv[k]["lo"], d_iv[k]["hi"]
        out["a"][k] = "+" if lo > 0 else "-" if hi < 0 else "0"
        out["b"][k] = "+" if lo > 0 and all(v > 0 for v in seeds) else \
            "-" if hi < 0 and all(v < 0 for v in seeds) else "0"
        v = ag.verdict(k, t_iv[k], seeds)  # (c) = 실제 판정 함수
        out["c"][k] = "+" if v in ("H1 지지", "양의 효과") else "-" if v == "반대 방향" else "0"
    return out, {k: list(sv[k]["values"].values()) for k in CONTRASTS}


def run(n_sims, delta_b, sigma, seed=0):
    """판정 비율: {규칙: {대비: {"+": 비율, "-": 비율, "any": 비율}}}, seed별 ΔU 값 모음."""
    rng = np.random.default_rng(seed)
    counts = {r: {k: {"+": 0, "-": 0} for k in CONTRASTS} for r in RULES}
    du_seed = []
    for i in range(n_sims):
        res, seeds = judge(simulate(rng, sigma, delta_b), boot_seed=i)
        du_seed.append(seeds["dU"])
        for r in RULES:
            for k in CONTRASTS:
                if res[r][k] != "0":
                    counts[r][k][res[r][k]] += 1
    rates = {r: {k: {"+": c["+"] / n_sims, "-": c["-"] / n_sims, "any": (c["+"] + c["-"]) / n_sims}
                 for k, c in counts[r].items()} for r in RULES}
    return rates, np.array(du_seed)


def table(sigma, n_sims=N_SIMS, extra_deltas=()):
    """보고용 표: 효과 없음 / 2σ_t / 4σ_t (+ extra) × 규칙 × 대비."""
    scen = [("효과 없음", 0.0), ("δ = 2σ_t", 2 * sigma), ("δ = 4σ_t", 4 * sigma)] + list(extra_deltas)
    rows, res = [], {}
    for name, delta in scen:
        rates, du = run(n_sims, delta, sigma)
        res[name] = rates
        for r in RULES:
            # 효과 없음: 판정(불확정 아님) 비율 = 거짓 판정률. 효과 있음: ΔU·I는 "+" 비율 = 검출률, ΔT는 판정 비율 = 거짓.
            cells = []
            for k in CONTRASTS:
                v = rates[r][k]["any"] if (delta == 0 or k == "dT") else rates[r][k]["+"]
                cells.append(f"{v:.3f}")
            rows.append(f"| {name} (δ={delta:.4f}) | ({r}) | " + " | ".join(cells) + " |")
    return res, rows


# 테스트 -------------------------------------------------------------------------
def test_noise_calibration():
    sigma = noise_scale(PAIRS)
    _r, du = run(100, 0.0, sigma, seed=1)
    sd = float(np.mean(np.std(du, axis=1, ddof=1)))  # seed 3개의 ΔU 표준편차, 시뮬레이션 평균
    pooled = float(np.std(du - du.mean(axis=1, keepdims=True), ddof=0) * np.sqrt(3 / 2))
    print(f"\n[학습 잡음] σ_t = σ_p = {sigma:.5f}, 유효 질병 수 {1 / (np.unique([d for d, _c in PAIRS], return_counts=True)[1] ** 2 / len(PAIRS) ** 2).sum():.1f}"
          f" → seed별 ΔU 표준편차 평균 {sd:.5f}, 합동 {pooled:.5f} (목표 {TARGET_SEED_SD})")
    assert 0.0010 < pooled < 0.0020


def test_false_and_detection_rates():
    sigma = noise_scale(PAIRS)
    res, rows = table(sigma)
    print("\n| 시나리오 | 규칙 | ΔU | ΔT | I |\n|---|---|---:|---:|---:|\n" + "\n".join(rows))
    null = res["효과 없음"]
    for k in CONTRASTS:
        assert null["c"][k]["any"] <= null["b"][k]["any"] <= null["a"][k]["any"], (k, null)
    assert null["c"]["I"]["any"] <= 0.05
    for name in ("δ = 2σ_t", "δ = 4σ_t"):
        for k in ("dU", "I"):
            assert res[name]["c"][k]["+"] >= 0.8, (name, k, res[name]["c"][k])
            assert res[name]["c"][k]["-"] == 0.0


def test_rule_c_is_aggregate_verdict():
    """(c)가 aggregate.summarize_model의 판정과 같은 함수·구간을 쓰는지: 상수 seed 효과 데이터로 확인."""
    rng = np.random.default_rng(3)
    oof = simulate(rng, noise_scale(PAIRS), delta_b=0.05)
    res, _s = judge(oof, boot_seed=0)
    assert res["c"]["dU"] == "+" and res["c"]["I"] == "+"
