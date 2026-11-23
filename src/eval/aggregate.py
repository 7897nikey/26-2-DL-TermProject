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
def load_runs(out_dir, model, split="test"):
    """{조건: {(fold, seed): {"records", "meta", "path"}}}, 경고 목록. 일관성이 어긋나면 AggregateError."""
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
            meta = run_eval.read_meta(path.with_suffix(".meta.json"))
            recs = records.read_records(path)
            want = {"model_name": model, "condition": cond, "fold": fold, "seed": seed, "split": split}
            got = {k: meta.get(k) for k in want}
            if got != want:
                raise AggregateError(f"{path}: 파일 이름과 meta가 다르다 {got} != {want}")
            if any((r["model"], r["condition"], r["fold"], r["seed"], r["split"]) != (model, cond, fold, seed, split)
                   for r in recs):
                raise AggregateError(f"{path}: 기록 줄의 model/condition/fold/seed/split이 파일과 다르다")
            runs.setdefault(cond, {})[(fold, seed)] = {"records": recs, "meta": meta, "path": str(path)}

    missing = [c for c in MAIN_CONDITIONS if c not in runs]
    if missing:
        raise AggregateError(f"조건이 없다: {missing} (ΔU, ΔT, I에 A·B·C·D가 모두 필요)")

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
            vals[m["adapter_info"].get(key)].append(f"{c}/fold{k[0]}_seed{k[1]}")
        if len(vals) > 1:
            raise AggregateError(f"adapter {key}가 실행마다 다르다: {_short_groups(vals)}")

    seeds_of = {}
    for c, d in runs.items():
        by_seed = defaultdict(set)
        for fold, seed in d:
            by_seed[seed].add(fold)
        for seed, folds in by_seed.items():
            if folds != set(FOLDS):
                raise AggregateError(f"조건 {c} seed {seed}: fold {sorted(set(FOLDS) - folds)}가 없다"
                                     f"{' (모르는 fold ' + str(sorted(folds - set(FOLDS))) + ')' if folds - set(FOLDS) else ''}")
        seeds_of[c] = sorted(by_seed)
    ref = seeds_of["A"]
    for c, s in seeds_of.items():
        if s != ref:
            raise AggregateError(f"조건마다 seed 집합이 다르다: A {ref} vs {c} {s}")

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
        warnings.append(f"음성 샘플링을 대조하지 못한 실행(sampling_verified=false) {len(unverified)}개: "
                        f"{_short_list(unverified)}")
    return runs, warnings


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
    """{조건: 값} → ΔU, ΔT, I (+ A′ 분해)."""
    out = {"dU": values["B"] - values["A"], "dT": values["D"] - values["C"]}
    out["I"] = out["dU"] - out["dT"]
    if AUX_CONDITION in values:
        out["Aprime_minus_A"] = values[AUX_CONDITION] - values["A"]
        out["B_minus_Aprime"] = values["B"] - values[AUX_CONDITION]
    return out


def _contrast_arrays(m):
    """m: {조건: 배열} → {이름: 배열} (bootstrap 값용)."""
    return contrasts(m)


# (d) 질병 단위 bootstrap ----------------------------------------------------------------
def disease_sums(oof):
    """질병별 rr 합 S [D x 조건]과 쌍 수 n [D]. 조건 순서는 반환한 conds."""
    diseases = sorted({d for d, _c in oof["pairs"]})
    idx = {d: i for i, d in enumerate(diseases)}
    conds = list(oof["rr"])
    S = np.zeros((len(diseases), len(conds)))
    n = np.zeros(len(diseases))
    for j, (d, _c) in enumerate(oof["pairs"]):
        n[idx[d]] += 1
        for k, c in enumerate(conds):
            S[idx[d], k] += oof["rr"][c][j]
    return diseases, conds, S, n


def bootstrap_counts(n_diseases, n_boot, seed=0):
    """[n_boot x D] 질병별 뽑힌 횟수 (질병 D개 복원추출). 모든 조건에 같은 행렬을 쓴다."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_diseases, [1.0 / n_diseases] * n_diseases, size=n_boot)


def bootstrap_mrr(counts, S, n):
    """[n_boot x 조건] micro MRR = (counts @ S) / (counts @ n).

    macOS Accelerate BLAS + numpy 2.x에서 큰 행렬 곱이 값은 맞는데 divide/overflow 경고를 잘못 내는 경우가 있어
    이 계산에서만 경고를 끄고, 대신 결과가 모두 유한한지 확인한다.
    """
    counts = np.asarray(counts, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = (counts @ S) / (counts @ n)[:, None]
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("bootstrap MRR에 NaN/inf가 있다")
    return out


def bootstrap(oof, n_boot=10000, seed=0, level=0.95):
    diseases, conds, S, n = disease_sums(oof)
    counts = bootstrap_counts(len(diseases), n_boot, seed)
    mrr = bootstrap_mrr(counts, S, n)
    by_cond = {c: mrr[:, k] for k, c in enumerate(conds)}
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for name, vals in _contrast_arrays(by_cond).items():
        out[name] = {"lo": float(np.percentile(vals, lo)), "hi": float(np.percentile(vals, hi)),
                     "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if n_boot > 1 else float("nan")}
    return {"n_diseases": len(diseases), "n_boot": n_boot, "seed": seed, "level": level, "intervals": out,
            "_samples": _contrast_arrays(by_cond)}


# (e) 학습 변동 ---------------------------------------------------------------------
def seed_variation(oof):
    seeds = list(next(iter(oof["rr_by_seed"].values())))
    per_seed = {}
    for s in seeds:
        micro = {c: float(oof["rr_by_seed"][c][s].mean()) for c in oof["rr_by_seed"]}
        per_seed[s] = contrasts(micro)
    names = list(next(iter(per_seed.values())))
    stats = {}
    for name in names:
        v = np.array([per_seed[s][name] for s in seeds])
        stats[name] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                       "values": {str(s): float(per_seed[s][name]) for s in seeds}}
    return {"seeds": seeds, "stats": stats}


# (f) 요약·보고서 -------------------------------------------------------------------
def summarize_model(out_dir, model, settings=SETTINGS, split="test", splits_dir=DEFAULT_SPLITS,
                    n_boot=10000, boot_seed=0):
    runs, warnings = load_runs(out_dir, model, split)
    sha = next(iter(next(iter(runs.values())).values()))["meta"]["manifest_sha256"]
    manifest = _manifest(splits_dir, sha)
    n_test = sum(f[split] for f in manifest["folds"].values())
    q = sum(f[f"excluded_{split}"] for f in manifest["folds"].values())
    expected = {"E1": n_test - q, "E2": n_test - q, "E3": n_test}
    if "E2" in settings and "E3" in settings:
        check_e2_e3(runs)

    any_meta = next(iter(runs["A"].values()))["meta"]
    out = {"model": model, "split": split, "warnings": warnings,
           "conditions": sorted(runs), "seeds": sorted({s for _f, s in runs["A"]}),
           "manifest_sha256": sha, "direction": any_meta["adapter_info"]["direction"],
           "zero_isolated": any_meta["adapter_info"]["zero_isolated"],
           "n_test_pairs": n_test, "q_outside_common": q, "settings": {},
           "notes": {"bootstrap": BOOTSTRAP_NOTE, "interpretation": INTERPRETATION_NOTE}}
    for st in settings:
        oof = out_of_fold(runs, st, splits_dir, split)
        if len(oof["pairs"]) != expected[st]:
            raise AggregateError(f"{st}: 합친 쌍 수 {len(oof['pairs'])} != 기대 {expected[st]} (manifest)")
        pm = point_metrics(oof)
        micro = {c: v["mrr_micro"] for c, v in pm.items()}
        macro = {c: v["mrr_macro"] for c, v in pm.items()}
        dm = contrasts(micro)
        if AUX_CONDITION in micro:
            total = dm["Aprime_minus_A"] + dm["B_minus_Aprime"]
            assert abs(total - (micro["B"] - micro["A"])) <= 1e-12, (total, micro["B"] - micro["A"])
        boot = bootstrap(oof, n_boot=n_boot, seed=boot_seed)
        boot.pop("_samples")
        out["settings"][st] = {
            "n_pairs": len(oof["pairs"]), "evaluated_ratio": len(oof["pairs"]) / n_test,
            "conditions": pm, "contrasts_micro": dm, "contrasts_macro": contrasts(macro),
            "bootstrap_micro": boot, "seed_variation_micro": seed_variation(oof)}

    if "E2" in out["settings"] and "E3" in out["settings"]:
        bound = q / n_test
        diffs = {}
        for c in out["conditions"]:
            diff = out["settings"]["E2"]["conditions"][c]["mrr_micro"] - \
                out["settings"]["E3"]["conditions"][c]["mrr_micro"]
            assert abs(diff) <= bound + 1e-12, (c, diff, bound)
            diffs[c] = diff
        out["e2_minus_e3"] = {"bound": bound, "q": q, "n_test": n_test, "diff_micro": diffs}
    return out


CONTRAST_LABELS = {"dU": "ΔU = B − A", "dT": "ΔT = D − C", "I": "I = ΔU − ΔT",
                   "Aprime_minus_A": "A′ − A", "B_minus_Aprime": "B − A′"}
COND_LABELS = {"A": "A", "B": "B", "C": "C", "D": "D", "A_prime": "A′"}


def _f(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_report(summary, path_md, path_json):
    path_md, path_json = Path(path_md), Path(path_json)
    path_md.parent.mkdir(parents=True, exist_ok=True)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    with open(path_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(run_eval._nan_to_none(summary), f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    L = [f"# 집계 보고서: {summary['model']} ({summary['split']})", ""]
    L += ["## 경고", ""]
    L += [f"- {w}" for w in summary["warnings"]] or ["- 없음"]
    L += ["", f"- 조건: {', '.join(COND_LABELS[c] for c in summary['conditions'])} / seed: {summary['seeds']} / "
          f"점수 방향: {summary['direction']} / 고립 0 벡터: {summary['zero_isolated']}",
          f"- splits manifest sha256: `{summary['manifest_sha256'][:16]}…`", ""]
    for st, s in summary["settings"].items():
        L += [f"## {st} (평가 쌍 {s['n_pairs']}/{summary['n_test_pairs']} = {s['evaluated_ratio']:.1%})", ""]
        L += ["| 조건 | micro MRR (주) | macro MRR | hits@10 | mean rank |", "|---|---:|---:|---:|---:|"]
        for c in summary["conditions"]:
            m = s["conditions"][c]
            L.append(f"| {COND_LABELS[c]} | {_f(m['mrr_micro'])} | {_f(m['mrr_macro'])} | {_f(m['hits@10'])} | "
                     f"{_f(m['mean_rank'], 1)} |")
        b = s["bootstrap_micro"]
        L += ["", f"질병 단위 bootstrap: 질병 {b['n_diseases']}개, {b['n_boot']}회, seed {b['seed']}, "
              f"{b['level']:.0%} 백분위 구간. {BOOTSTRAP_NOTE}", ""]
        L += ["| 대비 | micro (점추정) | 95% 구간 | macro (점추정) | seed별 micro | seed 평균 ± sd |",
              "|---|---:|---|---:|---|---|"]
        sv = s["seed_variation_micro"]["stats"]
        for k, v in s["contrasts_micro"].items():
            iv = b["intervals"][k]
            seeds = ", ".join(_f(x) for x in sv[k]["values"].values())
            L.append(f"| {CONTRAST_LABELS[k]} | {_f(v)} | [{_f(iv['lo'])}, {_f(iv['hi'])}] | "
                     f"{_f(s['contrasts_macro'][k])} | {seeds} | {_f(sv[k]['mean'])} ± {_f(sv[k]['sd'])} |")
        L.append("")
    if "e2_minus_e3" in summary:
        e = summary["e2_minus_e3"]
        L += ["## E2 − E3 (쿼리 제외 효과)", "",
              f"상한 q/N = {e['q']}/{e['n_test']} = {e['bound']:.4f} (common 밖 시험 쌍 수 q). 모든 조건이 상한 이내.", "",
              "| 조건 | E2 − E3 micro |", "|---|---:|"]
        L += [f"| {COND_LABELS[c]} | {_f(d, 5)} |" for c, d in e["diff_micro"].items()]
        L.append("")
    L += ["## 해석 주의", "", f"- {INTERPRETATION_NOTE}", f"- {BOOTSTRAP_NOTE}", ""]
    path_md.write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="조건별 결과 집계 보고서 (ΔU, ΔT, I, bootstrap)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--report", required=True, help="markdown 경로 (JSON은 같은 이름 .json)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--split", default="test", choices=("test", "valid"))
    ap.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args(argv)
    summary = summarize_model(args.out_dir, args.model, split=args.split, splits_dir=args.splits_dir,
                              n_boot=args.n_boot, boot_seed=args.boot_seed)
    js = args.json or str(Path(args.report).with_suffix(".json"))
    write_report(summary, args.report, js)
    print(f"보고서: {args.report} / {js}")
    for w in summary["warnings"]:
        print("경고:", w)


if __name__ == "__main__":
    main()
