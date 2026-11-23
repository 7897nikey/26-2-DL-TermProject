"""집계·통계: 모델 하나의 조건별 결과를 모아 ΔU, ΔT, I, A′ 분해, 질병 단위 bootstrap, seed 변동을 낸다.

기준: docs/data_prep_plan.md "프로젝트 배경"(ΔU, ΔT, I), "I의 해석 범위", 7절 "평가 세 가지"·"집계와 통계",
8절 "보조 조건 A′". 입력은 run_eval.evaluate_model이 남긴
{out_dir}/{model}/{condition}/fold{k}_seed{s}_{split}.tsv (+ .meta.json).

사용: python src/eval/aggregate.py --out-dir <결과 폴더> --model <이름> --report <경로.md>
Python 3.9 호환.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ranking  # noqa: E402
import records  # noqa: E402
import run_eval  # noqa: E402

MAIN_CONDITIONS = ("A", "B", "C", "D")
AUX_CONDITION = "A_prime"
FOLDS = (1, 2, 3, 4, 5)
SETTINGS = ("E1", "E2", "E3")
DEFAULT_SPLITS = Path(__file__).resolve().parents[2] / "splits"
FILE_RE = re.compile(r"fold(\d+)_seed(-?\d+)_(valid|test)\.tsv")
BOOTSTRAP_NOTE = "이 구간은 seed 평균 예측에 대한 질병 표본 변동만 반영한다 (계획서 7절). 학습 변동은 seed 변동 표를 본다."
INTERPRETATION_NOTE = ("I는 유전자 제거 효과와 샘플링 방식의 상호작용이다. 유전자를 제거하면 음성 후보 말고도 양성 관계 구성, "
                       "CtD 비중, 메시지 전달 경로, epoch당 업데이트 수가 바뀌므로 I > 0만으로 후보 구성 변화가 원인이라고 "
                       "단정하지 않는다 (계획서 'I의 해석 범위').")


class AggregateError(ValueError):
    """결과 파일 묶음이 집계 전제와 맞지 않을 때."""


# (a) 결과 모으기 ------------------------------------------------------------------
def load_runs(out_dir, model, split="test", preliminary=False):
    """{조건: {(fold, seed): {"records", "meta", "path"}}}, 경고 목록. 일관성이 어긋나면 AggregateError.

    preliminary=True면 조건 일부·fold 일부만 있어도 된다. 단 모든 (조건, seed)의 fold 집합은 같아야 한다
    (쌍 집합을 맞추려면). manifest·direction·zero_isolated·seed 집합 검사는 그대로 한다.
    """
    root = Path(out_dir) / model
    if not root.is_dir():
        raise AggregateError(f"결과 폴더가 없다: {root}")
    runs = {}
    for cond_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cond = cond_dir.name
        if cond not in MAIN_CONDITIONS + (AUX_CONDITION,):
            raise AggregateError(f"모르는 조건 폴더: {cond_dir}")
        for path in sorted(cond_dir.glob(f"fold*_seed*_{split}.tsv")):
            m = FILE_RE.fullmatch(path.name)
            if not m:
                raise AggregateError(f"파일 이름 형식이 다르다: {path}")
            fold, seed = int(m.group(1)), int(m.group(2))
            meta_path = path.with_suffix(".meta.json")
            try:
                meta = run_eval.read_meta(meta_path)
                recs = records.read_records(path)
            except (OSError, ValueError, KeyError) as e:  # meta 없음, json 오류, 헤더·형식 오류
                raise AggregateError(f"{path}: 결과 파일을 읽을 수 없다 ({type(e).__name__}: {e}). "
                                     "평가가 중간에 끊긴 실행이면 다시 평가하라")
            want = {"model_name": model, "condition": cond, "fold": fold, "seed": seed, "split": split}
            got = {k: meta.get(k) for k in want}
            if got != want:
                raise AggregateError(f"{path}: 파일 이름과 meta가 다르다 {got} != {want}")
            if any((r["model"], r["condition"], r["fold"], r["seed"], r["split"]) != (model, cond, fold, seed, split)
                   for r in recs):
                raise AggregateError(f"{path}: 기록 줄의 model/condition/fold/seed/split이 파일과 다르다")
            runs.setdefault(cond, {})[(fold, seed)] = {"records": recs, "meta": meta, "path": str(path)}

    if not runs:
        raise AggregateError(f"{root}에 {split} 결과가 없다")
    missing = [c for c in MAIN_CONDITIONS if c not in runs]
    if missing and not preliminary:
        raise AggregateError(f"조건이 없다: {missing} (ΔU, ΔT, I에 A·B·C·D가 모두 필요; 일부만으로 보려면 "
                             "--preliminary)")

    all_meta = [(c, k, r["meta"]) for c, d in runs.items() for k, r in d.items()]
    for key, label in (("manifest_sha256", "splits manifest sha256"),):
        vals = defaultdict(list)
        for c, k, m in all_meta:
            vals[m.get(key)].append(f"{c}/fold{k[0]}_seed{k[1]}")
        if len(vals) > 1:
            raise AggregateError(f"{label}이 실행마다 다르다: {_short_groups(vals)}")
    for key in ("direction", "zero_isolated"):
        vals = defaultdict(list)
        for c, k, m in all_meta:
            vals[(m.get("adapter_info") or {}).get(key)].append(f"{c}/fold{k[0]}_seed{k[1]}")
        if len(vals) > 1:
            raise AggregateError(f"adapter {key}가 실행마다 다르다: {_short_groups(vals)}")
    sampling_warning = _check_sampling_signatures(all_meta)

    seeds_of, fold_sets = {}, defaultdict(list)
    for c, d in runs.items():
        by_seed = defaultdict(set)
        for fold, seed in d:
            by_seed[seed].add(fold)
        for seed, folds in by_seed.items():
            unknown = sorted(folds - set(FOLDS))
            if unknown:
                raise AggregateError(f"조건 {c} seed {seed}: 모르는 fold {unknown}")
            if folds != set(FOLDS) and not preliminary:
                raise AggregateError(f"조건 {c} seed {seed}: fold {sorted(set(FOLDS) - folds)}가 없다 "
                                     "(일부만으로 보려면 --preliminary)")
            fold_sets[tuple(sorted(folds))].append(f"{c}/seed{seed}")
        seeds_of[c] = sorted(by_seed)
    if len(fold_sets) > 1:
        raise AggregateError(f"조건·seed마다 fold 집합이 다르다: {_short_groups(fold_sets)}")
    ref_cond = "A" if "A" in seeds_of else sorted(seeds_of)[0]
    ref = seeds_of[ref_cond]
    for c, s in seeds_of.items():
        if s != ref:
            raise AggregateError(f"조건마다 seed 집합이 다르다: {ref_cond} {ref} vs {c} {s}")

    warnings = []
    commits = defaultdict(list)
    for c, k, m in all_meta:
        commits[m.get("git_commit")].append(f"{c}/fold{k[0]}_seed{k[1]}")
    if len(commits) > 1:
        warnings.append(f"git commit이 실행마다 다르다: {_short_groups(commits)}")
    dirty = sorted(f"{c}/fold{k[0]}_seed{k[1]}" for c, k, m in all_meta if m.get("git_dirty") is True)
    if dirty:
        warnings.append(f"커밋 안 된 코드 변경(git_dirty=true)으로 만든 실행 {len(dirty)}개: {_short_list(dirty)}")
    unverified = sorted(f"{c}/fold{k[0]}_seed{k[1]}" for c, k, m in all_meta if m.get("sampling_verified") is False)
    if unverified:
        warnings.append(f"음성 샘플링을 대조하지 못했거나 계획서와 다른 실행(sampling_verified=false) {len(unverified)}개: "
                        f"{_short_list(unverified)}")
    nonplan = sorted(f"{c}/fold{k[0]}_seed{k[1]}" for c, k, m in all_meta
                     if (m.get("sampling_check") or {}).get("nonplan_sampling"))
    if nonplan:
        warnings.append(f"계획서와 다른 음성 샘플링(user.allow_nonplan_sampling)으로 학습한 실행 {len(nonplan)}개: "
                        f"{_short_list(nonplan)}")
    id_unverified = sorted(f"{c}/fold{k[0]}_seed{k[1]}" for c, k, m in all_meta if m.get("id_map_verified") is False)
    if id_unverified:
        warnings.append(f"LibKGE 번호표를 학습 때와 대조하지 못한 실행(id_map_verified=false) {len(id_unverified)}개: "
                        f"{_short_list(id_unverified)}")
    if sampling_warning:
        warnings.append(sampling_warning)
    return runs, warnings


SIGNATURE_KEY = "sampling_signature"


def _check_sampling_signatures(all_meta):
    """조건 간 음성 샘플링 설정(train_type, 역관계 방식, num_samples, filtering)이 같은지.

    음성 후보 집합(풀)은 조건마다 원래 다르므로 비교하지 않는다. 일부 실행에만 기록이 있거나 기록이 다르면
    AggregateError. 모든 실행에 기록이 없으면(팀 PyTorch 학습 등) 경고 문자열을 돌려준다.
    """
    sigs = defaultdict(list)
    for c, k, m in all_meta:
        sig = m.get(SIGNATURE_KEY)
        sigs[None if sig is None else json.dumps(sig, sort_keys=True)].append(f"{c}/fold{k[0]}_seed{k[1]}")
    if None in sigs and len(sigs) > 1:
        raise AggregateError(f"음성 샘플링 설정({SIGNATURE_KEY}) 기록이 일부 실행에만 있다: {_short_groups(sigs)}")
    if len(sigs) > 1:
        raise AggregateError(f"조건·실행마다 음성 샘플링 설정(역관계 방식, num_samples, filtering)이 다르다: "
                             f"{_short_groups(sigs)}")
    if None in sigs:
        return (f"음성 샘플링 설정({SIGNATURE_KEY}) 기록이 없어 조건 간에 같은지 대조하지 못했다 "
                f"({len(sigs[None])}개 실행). 팀 PyTorch 학습이면 evaluate_model(extra_meta=...)로 남긴다")
    return None


def _short_list(items, n=6):
    return ", ".join(items[:n]) + (f" 외 {len(items) - n}개" if len(items) > n else "")


def _short_groups(groups):
    return "; ".join(f"{k!r}: {_short_list(sorted(v), 3)}" for k, v in groups.items())


def _manifest(splits_dir, expected_sha):
    path = Path(splits_dir) / "manifest.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != expected_sha:
        raise AggregateError(f"splits manifest sha256이 결과의 것과 다르다: {path} {sha[:12]} != {expected_sha[:12]}")
    return json.loads(path.read_text(encoding="utf-8"))


# (b) out-of-fold 합치기 ------------------------------------------------------------
def out_of_fold(runs, setting, splits_dir, split="test"):
    """seed마다 5 fold test 기록을 합치고 쌍마다 seed 평균. 반환 dict:
    pairs [(disease, drug)] 정렬, rr {조건: [쌍]} (seed 평균), rr_by_seed {조건: {seed: [쌍]}},
    rank_by_seed {조건: {seed: [쌍]}}."""
    pair_sets = {}
    per = {}  # 조건 -> seed -> {쌍: (rr, rank)}
    for c, d in runs.items():
        per[c] = {}
        for (fold, seed), run in sorted(d.items()):
            got = per[c].setdefault(seed, {})
            fold_pairs = _fold_pairs(splits_dir, fold, split)
            for r in run["records"]:
                if r["setting"] != setting:
                    continue
                key = (r["disease_id"], r["drug_id"])
                if key in got:
                    raise AggregateError(f"조건 {c} seed {seed} {setting}: 쌍 {key}가 두 번 나온다 (fold {fold} 포함)")
                if key not in fold_pairs:
                    raise AggregateError(f"조건 {c} seed {seed} fold {fold} {setting}: 쌍 {key}가 그 fold의 {split}에 없다")
                got[key] = (r["rr"], r["rank"])
        for seed, got in per[c].items():
            s = frozenset(got)
            pair_sets.setdefault(s, []).append(f"{c}/seed{seed}")
    if len(pair_sets) > 1:
        groups = "; ".join(f"{_short_list(names, 3)}: 쌍 {len(ps)}개" for ps, names in pair_sets.items())
        raise AggregateError(f"{setting}: 조건·seed마다 쌍 집합이 다르다 ({groups})")
    pairs = sorted(next(iter(pair_sets)))
    rr_by_seed = {c: {s: np.array([v[p][0] for p in pairs]) for s, v in sorted(per[c].items())} for c in per}
    rank_by_seed = {c: {s: np.array([v[p][1] for p in pairs]) for s, v in sorted(per[c].items())} for c in per}
    rr = {c: np.mean(np.stack(list(rr_by_seed[c].values())), axis=0) for c in per}
    return {"pairs": pairs, "rr": rr, "rr_by_seed": rr_by_seed, "rank_by_seed": rank_by_seed}


_FOLD_PAIRS = {}


def _fold_pairs(splits_dir, fold, split):
    key = (str(Path(splits_dir).resolve()), fold, split)
    if key not in _FOLD_PAIRS:
        _FOLD_PAIRS[key] = {(d, c) for c, d in ranking.read_pairs(Path(splits_dir) / f"fold{fold}" / f"{split}.tsv")}
    return _FOLD_PAIRS[key]


def check_e2_e3(runs):
    """같은 조건·seed·fold에서 E2와 E3에 공통인 쌍의 rr은 완전히 같아야 한다 (후보가 같고 쿼리만 다르다)."""
    for c, d in runs.items():
        for (fold, seed), run in d.items():
            e2 = {(r["disease_id"], r["drug_id"]): r["rr"] for r in run["records"] if r["setting"] == "E2"}
            e3 = {(r["disease_id"], r["drug_id"]): r["rr"] for r in run["records"] if r["setting"] == "E3"}
            bad = [k for k in e2.keys() & e3.keys() if e2[k] != e3[k]]
            if bad:
                raise AggregateError(f"조건 {c} fold {fold} seed {seed}: E2와 E3 공통 쌍 {len(bad)}개의 rr이 다르다 "
                                     f"(예: {bad[0]} E2 {e2[bad[0]]} vs E3 {e3[bad[0]]})")
            if not e2.keys() <= e3.keys():
                raise AggregateError(f"조건 {c} fold {fold} seed {seed}: E2 쌍이 E3에 없다")


# (c) 지표 -----------------------------------------------------------------------
def point_metrics(oof):
    """조건별 micro(주)·macro MRR, hits@10, mean_rank (seed 평균)."""
    diseases = np.array([d for d, _c in oof["pairs"]])
    out = {}
    for c, rr in oof["rr"].items():
        macro = float(np.mean([rr[diseases == d].mean() for d in np.unique(diseases)]))
        ranks = np.stack(list(oof["rank_by_seed"][c].values()))
        out[c] = {"mrr_micro": float(rr.mean()), "mrr_macro": macro,
                  "hits@10": float(np.mean(ranks <= 10)), "mean_rank": float(ranks.mean()),
                  "n_pairs": len(rr), "n_seeds": ranks.shape[0]}
    return out


def contrasts(values):
    """{조건: 값} → 계산할 수 있는 대비만: ΔU(A·B), ΔT(C·D), I(넷 다), A′ − A·B − A′(A′와 A·B)."""
    out = {}
    if "A" in values and "B" in values:
        out["dU"] = values["B"] - values["A"]
    if "C" in values and "D" in values:
        out["dT"] = values["D"] - values["C"]
    if "dU" in out and "dT" in out:
        out["I"] = out["dU"] - out["dT"]
    if AUX_CONDITION in values and "A" in values and "B" in values:
        out["Aprime_minus_A"] = values[AUX_CONDITION] - values["A"]
        out["B_minus_Aprime"] = values["B"] - values[AUX_CONDITION]
    return out


# (d) 질병 단위 bootstrap ----------------------------------------------------------------
def disease_sums(oof, rr=None):
    """질병별 rr 합 S [D x 조건]과 쌍 수 n [D]. rr: {조건: [쌍]} (기본: seed 평균 rr). 조건 순서는 conds."""
    rr = oof["rr"] if rr is None else rr
    diseases = sorted({d for d, _c in oof["pairs"]})
    pos = {d: i for i, d in enumerate(diseases)}
    idx = np.array([pos[d] for d, _c in oof["pairs"]], dtype=np.int64)
    conds = list(rr)
    S = np.zeros((len(diseases), len(conds)))
    for k, c in enumerate(conds):
        np.add.at(S[:, k], idx, rr[c])
    n = np.bincount(idx, minlength=len(diseases)).astype(np.float64)
    return diseases, conds, S, n


def bootstrap_counts(n_items, n_boot, seed=0):
    """[n_boot x n_items] 뽑힌 횟수 (n_items개 복원추출). 모든 조건에 같은 행렬을 쓴다."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_items, [1.0 / n_items] * n_items, size=n_boot)


def bootstrap_mrr(counts, S, n):
    """[n_boot x 조건] micro MRR = (counts @ S) / (counts @ n).

    macOS Accelerate BLAS + numpy 2.x에서 큰 행렬 곱이 값은 맞는데 divide/overflow 경고를 잘못 내는 경우가 있어
    이 계산에서만 경고를 끄고, 대신 결과가 모두 유한한지 확인한다.
    """
    counts = np.asarray(counts, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = (counts @ S) / (counts @ n)[:, None]
    _check_finite(out)
    return out


def _check_finite(x):
    if not np.all(np.isfinite(x)):
        raise FloatingPointError("bootstrap MRR에 NaN/inf가 있다")


def _intervals(samples, level):
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {name: {"lo": float(np.percentile(v, lo)), "hi": float(np.percentile(v, hi)), "mean": float(v.mean()),
                   "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan")} for name, v in samples.items()}


def bootstrap(oof, n_boot=10000, seed=0, level=0.95):
    """질병 단위 bootstrap (seed 평균 rr 고정). 계획서 7절대로 보고하지만 학습 변동을 반영하지 않아 판정에는 쓰지 않는다."""
    diseases, conds, S, n = disease_sums(oof)
    mrr = bootstrap_mrr(bootstrap_counts(len(diseases), n_boot, seed), S, n)
    samples = contrasts({c: mrr[:, k] for k, c in enumerate(conds)})
    return {"n_diseases": len(diseases), "n_boot": n_boot, "seed": seed, "level": level,
            "intervals": _intervals(samples, level), "_samples": samples}


def two_stage_draws(n_seeds, n_diseases, n_boot, seed=0):
    """2단계 bootstrap 표본: seed 뽑힌 횟수 [B x n_seeds], 질병 뽑힌 횟수 [B x D]. 한 rng에서 차례로 뽑는다."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_seeds, [1.0 / n_seeds] * n_seeds, size=n_boot)
    c = rng.multinomial(n_diseases, [1.0 / n_diseases] * n_diseases, size=n_boot)
    return w, c


def two_stage_mrr(w, c, S_seed, n):
    """[B x 조건] micro MRR. S_seed [n_seeds x D x 조건] = seed별 질병 rr 합.
    반복 b: 쌍별 rr = Σ_s w[b,s]·rr_s / n_seeds (뽑힌 seed 가중 평균), MRR = Σ_d c[b,d]·(그 질병 rr 합) / Σ_d c[b,d]·n_d."""
    w = np.asarray(w, dtype=np.float64) / S_seed.shape[0]
    c = np.asarray(c, dtype=np.float64)
    with np.errstate(all="ignore"):
        num = np.einsum("bs,bd,sdk->bk", w, c, S_seed, optimize=True)
        out = num / (c @ n)[:, None]
    _check_finite(out)
    return out


def two_stage_bootstrap(oof, n_boot=10000, seed=0, level=0.95):
    """seed·질병 2단계 bootstrap (학습 변동 근사). 판정(verdict)에 쓰는 구간. 모든 조건에 같은 seed·질병 표본."""
    seeds = list(next(iter(oof["rr_by_seed"].values())))
    conds = list(oof["rr_by_seed"])
    per_seed = []
    for s in seeds:
        diseases, cs, S, n = disease_sums(oof, {c: oof["rr_by_seed"][c][s] for c in conds})
        per_seed.append(S)
    S_seed = np.stack(per_seed)  # [n_seeds x D x 조건]
    w, c = two_stage_draws(len(seeds), len(diseases), n_boot, seed)
    mrr = two_stage_mrr(w, c, S_seed, n)
    samples = contrasts({cd: mrr[:, k] for k, cd in enumerate(cs)})
    return {"n_seeds": len(seeds), "n_diseases": len(diseases), "n_boot": n_boot, "seed": seed, "level": level,
            "label": f"seed·질병 2단계 bootstrap (학습 변동 근사, seed {len(seeds)}개라 거친 구간)",
            "intervals": _intervals(samples, level), "_samples": samples}


# (e) 학습 변동 ---------------------------------------------------------------------
def seed_variation(oof):
    seeds = list(next(iter(oof["rr_by_seed"].values())))
    per_seed = {s: contrasts({c: float(oof["rr_by_seed"][c][s].mean()) for c in oof["rr_by_seed"]})
                for s in seeds}
    stats = {}
    for name in per_seed[seeds[0]]:
        v = np.array([per_seed[s][name] for s in seeds])
        stats[name] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                       "values": {str(s): float(per_seed[s][name]) for s in seeds}}
    return {"seeds": seeds, "stats": stats}


# 판정 -------------------------------------------------------------------------
VERDICT_TARGETS = ("I", "dU", "dT")
RULE_TEXT = ("판정 규칙: seed·질병 2단계 bootstrap 95% 구간의 하한 > 0 이고 seed별 값이 모두 > 0 이면 "
             "\"H1 지지\"(I) / \"양의 효과\"(ΔU, ΔT), 상한 < 0 이고 seed별 값이 모두 < 0 이면 \"반대 방향\", "
             "그 외는 \"불확정\". 질병 단독 bootstrap 구간은 계획서 7절대로 보고하지만 학습 변동을 반영하지 않으므로 "
             "판정에 쓰지 않는다.")


SENSITIVITY_TEXT = ("민감도 분석: 위 판정에 seed별 대비 값의 t 구간(자유도 = seed 수 − 1, 95%)도 같은 방향으로 0을 피해야 "
                    "한다는 조건을 더한 판정. 주 판정이 그대로 나오면 \"유지\", 아니면 \"불확정\". seed마다 모든 질병이 함께 "
                    "움직이는 학습 변동(seed 3개로는 bootstrap이 과소추정)에 대한 점검이다.")


def verdict(name, interval, seed_values):
    """name ∈ {I, dU, dT}. interval: seed·질병 2단계 bootstrap {lo, hi}, seed_values: seed별 값 목록."""
    if interval["lo"] > 0 and all(v > 0 for v in seed_values):
        return "H1 지지" if name == "I" else "양의 효과"
    if interval["hi"] < 0 and all(v < 0 for v in seed_values):
        return "반대 방향"
    return "불확정"


def _t_cdf(x, df):
    """Student t 누적분포 (x >= 0). 정칙화 불완전 베타를 연분수로 계산 (scipy 없이)."""
    z = df / (df + x * x)
    a, b = df / 2.0, 0.5
    # I_z(a, b) — Numerical Recipes betacf
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(z) + b * math.log1p(-z)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * z / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for aa in (m * (b - m) * z / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * z / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    ibeta = math.exp(lbeta) * h / a
    return 1.0 - 0.5 * ibeta


def t_quantile(p, df):
    """Student t 분위수 (0.5 <= p < 1), 이분법."""
    if not (0.5 <= p < 1) or df < 1:
        raise ValueError(f"t_quantile: p={p}, df={df}")
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def seed_t_interval(seed_values, level=0.95):
    """seed별 대비 값의 t 구간 {lo, hi, df}. seed가 1개면 구간이 없다(lo=-inf, hi=inf)."""
    v = np.asarray(seed_values, dtype=np.float64)
    if len(v) < 2:
        return {"lo": float("-inf"), "hi": float("inf"), "df": 0}
    q = t_quantile((1 + level) / 2, len(v) - 1)
    half = q * v.std(ddof=1) / math.sqrt(len(v))
    return {"lo": float(v.mean() - half), "hi": float(v.mean() + half), "df": len(v) - 1}


def sensitivity(name, interval, seed_values, level=0.95):
    """민감도 분석 판정: 주 판정 + seed t 구간 조건. 반환 {"verdict", "label"(유지/불확정), "t_interval"}."""
    main = verdict(name, interval, seed_values)
    t = seed_t_interval(seed_values, level)
    if main == "반대 방향":
        sens = main if t["hi"] < 0 else "불확정"
    elif main != "불확정":
        sens = main if t["lo"] > 0 else "불확정"
    else:
        sens = "불확정"
    label = "유지" if main != "불확정" and sens == main else "불확정"
    return {"verdict": sens, "label": label, "t_interval": t}


# (f) 요약·보고서 -------------------------------------------------------------------
def summarize_model(out_dir, model, settings=SETTINGS, split="test", splits_dir=DEFAULT_SPLITS,
                    n_boot=10000, boot_seed=0, preliminary=False):
    runs, warnings = load_runs(out_dir, model, split, preliminary=preliminary)
    first = next(iter(next(iter(runs.values())).values()))["meta"]
    sha = first["manifest_sha256"]
    manifest = _manifest(splits_dir, sha)
    folds = sorted({f for d in runs.values() for f, _s in d})
    n_test = sum(manifest["folds"][f"fold{k}"][split] for k in folds)
    q = sum(manifest["folds"][f"fold{k}"][f"excluded_{split}"] for k in folds)
    expected = {"E1": n_test - q, "E2": n_test - q, "E3": n_test}
    if "E2" in settings and "E3" in settings:
        check_e2_e3(runs)

    conds = [c for c in MAIN_CONDITIONS + (AUX_CONDITION,) if c in runs]
    ref_cond = "A" if "A" in runs else conds[0]
    out = {"model": model, "split": split, "warnings": warnings, "preliminary": preliminary,
           "conditions": conds, "folds": folds, "seeds": sorted({s for _f, s in runs[ref_cond]}),
           "manifest_sha256": sha, "direction": first["adapter_info"]["direction"],
           "zero_isolated": first["adapter_info"]["zero_isolated"],
           "n_test_pairs": n_test, "q_outside_common": q, "settings": {},
           "notes": {"bootstrap": BOOTSTRAP_NOTE, "interpretation": INTERPRETATION_NOTE, "rule": RULE_TEXT,
                     "sensitivity": SENSITIVITY_TEXT}}
    for st in settings:
        oof = out_of_fold(runs, st, splits_dir, split)
        if len(oof["pairs"]) != expected[st]:
            raise AggregateError(f"{st}: 합친 쌍 수 {len(oof['pairs'])} != 기대 {expected[st]} (manifest, fold {folds})")
        pm = point_metrics(oof)
        micro = {c: v["mrr_micro"] for c, v in pm.items()}
        dm = contrasts(micro)
        if "Aprime_minus_A" in dm:
            total = dm["Aprime_minus_A"] + dm["B_minus_Aprime"]
            if not abs(total - dm["dU"]) <= 1e-12:
                raise AggregateError(f"A′ 분해 합 {total} != ΔU {dm['dU']}")
        boot = bootstrap(oof, n_boot=n_boot, seed=boot_seed)
        boot.pop("_samples")
        boot2 = two_stage_bootstrap(oof, n_boot=n_boot, seed=boot_seed)
        boot2.pop("_samples")
        sv = seed_variation(oof)
        verdicts, sens = {}, {}
        for name in VERDICT_TARGETS:
            if name in dm:
                seed_vals = list(sv["stats"][name]["values"].values())
                verdicts[name] = "예비" if preliminary else verdict(name, boot2["intervals"][name], seed_vals)
                s_ = sensitivity(name, boot2["intervals"][name], seed_vals)
                if preliminary:
                    s_ = {**s_, "verdict": "예비", "label": "예비"}
                sens[name] = s_
        out["settings"][st] = {
            "n_pairs": len(oof["pairs"]), "evaluated_ratio": len(oof["pairs"]) / n_test,
            "conditions": pm, "contrasts_micro": dm, "contrasts_macro": contrasts({c: v["mrr_macro"]
                                                                                 for c, v in pm.items()}),
            "bootstrap_micro": boot, "two_stage_bootstrap_micro": boot2, "seed_variation_micro": sv,
            "verdicts": verdicts, "sensitivity": sens}

    if "E2" in out["settings"] and "E3" in out["settings"]:
        bound = q / n_test
        diffs = {}
        for c in conds:
            diff = out["settings"]["E2"]["conditions"][c]["mrr_micro"] - \
                out["settings"]["E3"]["conditions"][c]["mrr_micro"]
            if not abs(diff) <= bound + 1e-12:
                raise AggregateError(f"조건 {c}: E2 − E3 micro {diff}가 상한 q/N = {bound}를 넘는다")
            diffs[c] = diff
        out["e2_minus_e3"] = {"bound": bound, "q": q, "n_test": n_test, "diff_micro": diffs}
    return out


CONTRAST_LABELS = {"dU": "ΔU = B − A", "dT": "ΔT = D − C", "I": "I = ΔU − ΔT",
                   "Aprime_minus_A": "A′ − A", "B_minus_Aprime": "B − A′"}
COND_LABELS = {"A": "A", "B": "B", "C": "C", "D": "D", "A_prime": "A′"}


def _f(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _sens_cell(x):
    if not x:
        return "—"
    if x["label"] == "예비":
        return "예비"
    t = x["t_interval"]
    return f"{x['label']} (seed t 구간 [{_f(t['lo'])}, {_f(t['hi'])}])" if t["df"] else x["label"]


def write_report(summary, path_md, path_json):
    path_md, path_json = Path(path_md), Path(path_json)
    path_md.parent.mkdir(parents=True, exist_ok=True)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    with open(path_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(run_eval._nan_to_none(summary), f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    cond_txt = ", ".join(COND_LABELS[c] for c in summary["conditions"])
    L = [f"# 집계 보고서: {summary['model']} ({summary['split']})", ""]
    if summary["preliminary"]:
        L += [f"**예비 결과: 조건 {cond_txt}, fold {', '.join(map(str, summary['folds']))}. "
              "최종 판정에 쓰지 않는다**", ""]
    L += ["## 경고", ""]
    L += [f"- {w}" for w in summary["warnings"]] or ["- 없음"]
    L += ["", f"- 조건: {cond_txt} / fold: {summary['folds']} / seed: {summary['seeds']} / "
          f"점수 방향: {summary['direction']} / 고립 0 벡터: {summary['zero_isolated']}",
          f"- splits manifest sha256: `{summary['manifest_sha256'][:16]}…`", "", f"> {RULE_TEXT}", "",
          f"> {SENSITIVITY_TEXT}", ""]
    for st, s in summary["settings"].items():
        L += [f"## {st} (평가 쌍 {s['n_pairs']}/{summary['n_test_pairs']} = {s['evaluated_ratio']:.1%})", ""]
        L += ["| 조건 | micro MRR (주) | macro MRR | hits@10 | mean rank |", "|---|---:|---:|---:|---:|"]
        for c in summary["conditions"]:
            m = s["conditions"][c]
            L.append(f"| {COND_LABELS[c]} | {_f(m['mrr_micro'])} | {_f(m['mrr_macro'])} | {_f(m['hits@10'])} | "
                     f"{_f(m['mean_rank'], 1)} |")
        b, b2 = s["bootstrap_micro"], s["two_stage_bootstrap_micro"]
        L += ["", f"- 질병 단위 bootstrap: 질병 {b['n_diseases']}개, {b['n_boot']}회, seed {b['seed']}, "
              f"{b['level']:.0%} 백분위 구간. {BOOTSTRAP_NOTE} 판정에는 쓰지 않는다.",
              f"- {b2['label']}: 같은 {b2['n_boot']}회. **판정은 이 구간과 seed별 부호로 내린다.**", ""]
        L += ["| 대비 | micro (점추정) | 질병 95% 구간 | 2단계 95% 구간 (판정) | macro (점추정) | seed별 micro | "
              "seed 평균 ± sd | 판정 | 민감도 분석 |", "|---|---:|---|---|---:|---|---|---|---|"]
        sv = s["seed_variation_micro"]["stats"]
        for k, v in s["contrasts_micro"].items():
            iv, iv2 = b["intervals"][k], b2["intervals"][k]
            seeds = ", ".join(_f(x) for x in sv[k]["values"].values())
            L.append(f"| {CONTRAST_LABELS[k]} | {_f(v)} | [{_f(iv['lo'])}, {_f(iv['hi'])}] | "
                     f"[{_f(iv2['lo'])}, {_f(iv2['hi'])}] | {_f(s['contrasts_macro'][k])} | {seeds} | "
                     f"{_f(sv[k]['mean'])} ± {_f(sv[k]['sd'])} | {s['verdicts'].get(k, '—')} | "
                     f"{_sens_cell(s.get('sensitivity', {}).get(k))} |")
        L.append("")
    if "e2_minus_e3" in summary:
        e = summary["e2_minus_e3"]
        L += ["## E2 − E3 (쿼리 제외 효과)", "",
              f"상한 q/N = {e['q']}/{e['n_test']} = {e['bound']:.4f} (common 밖 시험 쌍 수 q). 모든 조건이 상한 이내.", "",
              "| 조건 | E2 − E3 micro |", "|---|---:|"]
        L += [f"| {COND_LABELS[c]} | {_f(d, 5)} |" for c, d in e["diff_micro"].items()]
        L.append("")
    L += ["## 해석 주의", "", f"- {INTERPRETATION_NOTE}", f"- {BOOTSTRAP_NOTE}",
          "- E2·E3는 조건별 고립 개체를 0 벡터로 대체하는 평가 정책 아래의 성능이며, 고립 개체에 대한 학습된 예측 성능으로 "
          "해석하지 않는다 (계획서 7절).", ""]
    path_md.write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="조건별 결과 집계 보고서 (ΔU, ΔT, I, bootstrap, 판정)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--report", required=True, help="markdown 경로 (JSON은 같은 이름 .json)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--split", default="test", choices=("test", "valid"))
    ap.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--preliminary", action="store_true",
                    help="조건·fold 일부만으로 예비 집계 (판정은 '예비', 최종 판정에 쓰지 않는다)")
    args = ap.parse_args(argv)
    try:
        summary = summarize_model(args.out_dir, args.model, split=args.split, splits_dir=args.splits_dir,
                                  n_boot=args.n_boot, boot_seed=args.boot_seed, preliminary=args.preliminary)
    except AggregateError as e:
        print(f"[집계 오류] {e}", file=sys.stderr)
        return 2
    js = args.json or str(Path(args.report).with_suffix(".json"))
    write_report(summary, args.report, js)
    print(f"보고서: {args.report} / {js}")
    for w in summary["warnings"]:
        print("경고:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
