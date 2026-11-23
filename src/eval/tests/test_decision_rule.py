"""판정 규칙의 거짓 판정률·검출률 시뮬레이션 (모델 없이 합성 데이터). 실행 (저장소 루트에서):
    /opt/anaconda3/envs/hetkg/bin/python -m pytest -p no:cacheprovider src/eval/tests/test_decision_rule.py -q -s

합성 데이터: 실제 fold 구조의 E1 쌍(751개, 질병 77개)을 쓰고
    rr[쌍, 조건, seed] = clip(기본값[쌍] + 질병 학습 잡음[조건, seed, 질병] + 전역 학습 잡음[조건, seed]
                              + 쌍 잡음[쌍, 조건, seed] (+ δ, 조건 B만), 0, 1)
두 잡음 모형 (어느 쪽이든 seed별 ΔU 표준편차가 6단계 9번 무작위 DummyModel의 약 0.0015가 되게 맞춘다):
  - "질병별": 학습 잡음이 (조건, seed, 질병)마다 독립 (전역 잡음 0). 질병 bootstrap이 이미 잡는 성분이다.
  - "전역 50%": seed별 ΔU 분산의 절반을 (조건, seed)마다 모든 질병이 함께 움직이는 전역 성분으로 둔다.
    판정 규칙을 2단계 bootstrap으로 바꾼 원인(질병 구간이 무작위 모델에서 0을 피함)이 이 성분이다.
    50%는 가정이다. 실제 비율은 첫 실제 실험의 seed 결과로 다시 추정한다 (README 6절 운영 원칙).

규칙 (불확정이 아닌 판정 = "판정"):
  (a) 질병 bootstrap 구간만
  (b) 질병 구간 + seed 부호 일치 (7단계 규칙)
  (c) seed·질병 2단계 구간 + seed 부호 일치 (현재 주 판정, aggregate.verdict)
  (s) (c) + seed t 구간(자유도 2)도 0을 피함 (민감도 분석, aggregate.sensitivity)
거짓 판정률은 양방향 합계("any")와, H1처럼 방향이 정해진 주장("+" = 지지/양의 효과 쪽만)을 따로 센다.
시뮬레이션 1회가 약 0.01초라 기본 실행에서 시나리오마다 1000회씩 돈다 (전체 약 2분).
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

N_SIMS = 1000
N_BOOT = 2000
SEEDS = (0, 1, 2)
TARGET_SEED_SD = 0.0015   # 6단계 9번 무작위 모델의 seed별 ΔU 표준편차 크기
CONTRASTS = ("dU", "dT", "I")
RULES = ("a", "b", "c", "s")
NOISE_MODELS = {"질병별": 0.0, "전역 50%": 0.5}  # seed별 ΔU 분산 중 전역 성분 비율
EFFECTS = (0, 1, 2, 3, 4)                        # δ = 배수 × TARGET_SEED_SD (조건 B에 더함)


def e1_pairs():
    pairs = []
    for k in range(1, 6):
        fd = SPLITS / f"fold{k}"
        common = ranking.read_ids(fd / "candidates_common.txt")
        pairs += [(d, c) for c, d in ranking.read_pairs(fd / "test.tsv") if c in common and d in common]
    return sorted(pairs)


PAIRS = e1_pairs() if (SPLITS / "manifest.json").exists() else []


def noise_scale(pairs, global_share=0.0):
    """(σ_t = σ_p, σ_g): seed별 ΔU의 표준편차가 TARGET_SEED_SD, 그 분산 중 global_share가 전역 성분.
    ΔU_s = Σ_d w_d (t_B − t_A) + 쌍 잡음 평균 + (g_B − g_A) → 분산 = 2σ_t²(Σ w_d²) + 2σ_p²/N + 2σ_g²."""
    _ds, counts = np.unique([d for d, _c in pairs], return_counts=True)
    w = counts / counts.sum()
    var = TARGET_SEED_SD ** 2
    sigma = np.sqrt((1 - global_share) * var / (2 * ((w ** 2).sum() + 1 / len(pairs))))
    return float(sigma), float(np.sqrt(global_share * var / 2))


def simulate(rng, sigma, delta_b=0.0, pairs=PAIRS, sigma_g=0.0):
    """합성 oof. 조건 B에만 +delta_b (효과 있음)."""
    ds = sorted({d for d, _c in pairs})
    pos = {d: i for i, d in enumerate(ds)}
    didx = np.array([pos[d] for d, _c in pairs])
    base = rng.uniform(0.05, 0.5, len(pairs))
    rr_by_seed = {}
    for cond in ("A", "B", "C", "D"):
        rr_by_seed[cond] = {}
        for s in SEEDS:
            train = rng.normal(0, sigma, len(ds))[didx] + rng.normal(0, sigma_g)
            pair = rng.normal(0, sigma, len(pairs))
            rr = base + train + pair + (delta_b if cond == "B" else 0.0)
            rr_by_seed[cond][s] = np.clip(rr, 0.0, 1.0)
    rr = {c: np.mean(np.stack([v[s] for s in SEEDS]), axis=0) for c, v in rr_by_seed.items()}
    return {"pairs": pairs, "rr": rr, "rr_by_seed": rr_by_seed}


def _sign(v):
    return "+" if v in ("H1 지지", "양의 효과") else "-" if v == "반대 방향" else "0"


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
        out["c"][k] = _sign(ag.verdict(k, t_iv[k], seeds))                    # 실제 주 판정 함수
        out["s"][k] = _sign(ag.sensitivity(k, t_iv[k], seeds)["verdict"])     # 실제 민감도 함수
    return out, {k: list(sv[k]["values"].values()) for k in CONTRASTS}


def run(n_sims, delta_b, sigma, sigma_g=0.0, seed=0):
    """판정 비율: {규칙: {대비: {"+": 비율, "-": 비율, "any": 비율}}}, seed별 ΔU 값 모음."""
    rng = np.random.default_rng(seed)
    counts = {r: {k: {"+": 0, "-": 0} for k in CONTRASTS} for r in RULES}
    du_seed = []
    for i in range(n_sims):
        res, seeds = judge(simulate(rng, sigma, delta_b, sigma_g=sigma_g), boot_seed=i)
        du_seed.append(seeds["dU"])
        for r in RULES:
            for k in CONTRASTS:
                if res[r][k] != "0":
                    counts[r][k][res[r][k]] += 1
    rates = {r: {k: {"+": c["+"] / n_sims, "-": c["-"] / n_sims, "any": (c["+"] + c["-"]) / n_sims}
                 for k, c in counts[r].items()} for r in RULES}
    return rates, np.array(du_seed)


@pytest.fixture(scope="module")
def tables():
    """{잡음 모형: {효과 배수: rates}} — 모듈에서 한 번만 계산 (약 2분)."""
    out = {}
    for name, share in NOISE_MODELS.items():
        sigma, sigma_g = noise_scale(PAIRS, share)
        out[name] = {m: run(N_SIMS, m * TARGET_SEED_SD, sigma, sigma_g, seed=100 + m)[0] for m in EFFECTS}
    return out


def _se(p, n=N_SIMS):
    return float(np.sqrt(max(p * (1 - p), 1e-12) / n))


def print_tables(tables):
    """README 6절에 옮기는 표 (거짓 판정률: 양방향 합계 / 지지 쪽만, 검출률: "+" 비율)."""
    lines = []
    for name, res in tables.items():
        lines += [f"\n### 잡음 모형: {name} (시나리오마다 {N_SIMS}회, bootstrap {N_BOOT}회)",
                  "| 효과 δ (× seed sd 0.0015) | 규칙 | ΔU | ΔT (거짓) | I |", "|---|---|---:|---:|---:|"]
        for m in EFFECTS:
            for r in RULES:
                cells = []
                for k in CONTRASTS:
                    v = res[m][r][k]
                    if m == 0 or k == "dT":  # 거짓 판정률: 양방향 합계 / 지지 쪽만
                        cells.append(f"{v['any']:.3f} / {v['+']:.3f}")
                    else:                    # 검출률
                        cells.append(f"{v['+']:.3f}")
                lines.append(f"| {'없음' if m == 0 else f'{m}×'} | ({r}) | " + " | ".join(cells) + " |")
    print("\n".join(lines))


# 테스트 -------------------------------------------------------------------------
@pytest.mark.parametrize("model", list(NOISE_MODELS))
def test_noise_calibration(model):
    sigma, sigma_g = noise_scale(PAIRS, NOISE_MODELS[model])
    _r, du = run(200, 0.0, sigma, sigma_g, seed=1)
    pooled = float(np.std(du - du.mean(axis=1, keepdims=True), ddof=0) * np.sqrt(3 / 2))
    print(f"\n[{model}] σ_t = σ_p = {sigma:.5f}, σ_g = {sigma_g:.5f} → seed별 ΔU 합동 표준편차 {pooled:.5f} "
          f"(목표 {TARGET_SEED_SD})")
    assert 0.0012 < pooled < 0.0018


def test_false_and_detection_rates(tables):
    print_tables(tables)
    for name, res in tables.items():
        null = res[0]
        for k in CONTRASTS:
            # 민감도(s)는 주 판정(c)에 조건을 더한 것이라 판정이 더 적다 (구조상 항상 성립)
            assert null["s"][k]["any"] <= null["c"][k]["any"]
            assert null["c"][k]["any"] <= null["b"][k]["any"] + 3 * _se(null["b"][k]["any"]), (name, k)
        # 주 판정 거짓 판정률(양방향 합계)은 명목 5%에 몬테카를로 오차 3배 이내
        for k in CONTRASTS:
            assert null["c"][k]["any"] <= 0.05 + 3 * _se(0.05), (name, k, null["c"][k])
        for m in EFFECTS[1:]:
            for k in ("dU", "I"):
                assert res[m]["c"][k]["-"] <= 0.005, (name, m, k)          # 반대 방향 오판정은 거의 없다
                assert res[m]["s"][k]["+"] <= res[m]["c"][k]["+"]
            assert res[m]["c"]["dU"]["+"] >= res[m - 1]["c"]["dU"]["+"] - 3 * _se(0.5)  # 효과가 크면 검출 증가
        assert res[4]["c"]["dU"]["+"] >= 0.8, (name, res[4]["c"]["dU"])
    # 전역 성분이 있으면 질병 단독 구간(a)의 거짓 판정률이 명목 5%를 크게 넘는다 (규칙을 바꾼 이유)
    assert tables["전역 50%"][0]["a"]["dU"]["any"] > 0.10


def test_rule_c_is_aggregate_verdict():
    """(c)·(s)가 aggregate의 판정·민감도 함수와 같은 구간을 쓰는지: 큰 상수 효과 데이터로 확인."""
    rng = np.random.default_rng(3)
    oof = simulate(rng, noise_scale(PAIRS)[0], delta_b=0.05)
    res, _s = judge(oof, boot_seed=0)
    assert res["c"]["dU"] == "+" and res["c"]["I"] == "+"
    assert res["s"]["dU"] == "+" and res["s"]["I"] == "+"
