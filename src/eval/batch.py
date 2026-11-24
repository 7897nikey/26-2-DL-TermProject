"""일괄 평가: 실행 목록(runs.tsv)의 LibKGE 체크포인트를 차례로 시험 평가한다.

사용: python src/eval/batch.py --runs runs.tsv --splits-dir splits --out-dir results/eval [--overwrite]

runs.tsv (탭 구분, 헤더 필수):
    checkpoint  model  condition  fold  seed  [dataset_dir]
- 조건·fold·seed는 목록에 적힌 값만 쓴다 (폴더 이름에서 추측하지 않는다).
- checkpoint, dataset_dir가 상대경로면 runs.tsv가 있는 폴더 기준이다.
- 시작 전에 목록 자체를 검사한다: 헤더, 빈 값, 조건 이름, fold(1~5)·seed(정수) 형식,
  같은 (model, condition, fold, seed) 중복 → 하나라도 어긋나면 아무것도 실행하지 않고 에러.
- 줄마다 libkge_adapter.evaluate_checkpoint(split="test"). 한 줄이 실패해도 계속하고, 끝에 실패 목록
  (줄 번호, 에러 메시지)을 출력한다. 실패가 있으면 종료 코드 1.
- 결과(tsv와 meta.json)가 이미 있고, 그 meta의 checkpoint_sha256이 목록의 체크포인트 파일과 같을 때만 건너뛴다.
  체크포인트가 없거나, 해시가 다르거나(재학습 후 --overwrite를 잊은 경우), meta에 해시가 없으면 그 줄은 실패로
  보고한다(옛 결과가 조용히 집계되지 않게). --overwrite면 다시 평가한다.
"""
import argparse
import csv
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter  # noqa: E402
import run_eval  # noqa: E402


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def existing_matches(meta_path, checkpoint):
    """이미 있는 결과가 이 체크포인트로 만든 것인지. 아니면 ValueError/FileNotFoundError (메시지에 이유)."""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"체크포인트가 없다: {checkpoint} (이미 있는 결과를 이 체크포인트와 대조할 수 없다)")
    try:
        recorded = run_eval.read_meta(meta_path).get("checkpoint_sha256")
    except ValueError as e:  # json 오류
        raise ValueError(f"이미 있는 결과의 meta를 읽을 수 없다: {meta_path} ({e})")
    if recorded is None:
        raise ValueError(f"이미 있는 결과 {meta_path}에 checkpoint_sha256이 없어 이 체크포인트로 만든 것인지 모른다. "
                         "다시 평가하려면 --overwrite")
    now = _sha256(checkpoint)
    if recorded != now:
        raise ValueError(f"이미 있는 결과 {meta_path}는 다른 체크포인트로 만든 것이다 (기록 {recorded[:12]}…, "
                         f"목록의 체크포인트 {now[:12]}…). 다시 평가하려면 --overwrite")

REQUIRED = ("checkpoint", "model", "condition", "fold", "seed")
EXPECTED_ERRORS = (ValueError, FileNotFoundError, FileExistsError, IOError)
OPTIONAL = ("dataset_dir",)


class RunsFileError(ValueError):
    """실행 목록 자체가 잘못됐을 때 (아무것도 실행하지 않는다)."""


def read_runs(path):
    """runs.tsv → [{"line", "checkpoint", "model", "condition", "fold", "seed", "dataset_dir"}]."""
    path = Path(path)
    base = path.resolve().parent
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in header]
        unknown = [c for c in header if c not in REQUIRED + OPTIONAL]
        if missing or unknown:
            raise RunsFileError(f"{path}: 헤더가 다르다 (빠진 열 {missing}, 모르는 열 {unknown}). "
                                f"필수 {list(REQUIRED)}, 선택 {list(OPTIONAL)}")
        rows, problems, seen = [], [], {}
        for i, row in enumerate(reader, start=2):  # 1번 줄은 헤더
            if not any((v or "").strip() for v in row.values()):
                continue
            vals = {k: (row.get(k) or "").strip() for k in REQUIRED + OPTIONAL}
            empty = [k for k in REQUIRED if not vals[k]]
            if empty:
                problems.append(f"{i}번 줄: 빈 값 {empty}")
                continue
            if vals["condition"] not in adapter.CONDITIONS:
                problems.append(f"{i}번 줄: 모르는 조건 {vals['condition']!r} (가능: {list(adapter.CONDITIONS)})")
                continue
            try:
                fold, seed = int(vals["fold"]), int(vals["seed"])
            except ValueError:
                problems.append(f"{i}번 줄: fold·seed는 정수여야 한다 ({vals['fold']!r}, {vals['seed']!r})")
                continue
            if fold not in (1, 2, 3, 4, 5):
                problems.append(f"{i}번 줄: fold {fold}는 1~5가 아니다")
                continue
            key = (vals["model"], vals["condition"], fold, seed)
            if key in seen:
                problems.append(f"{i}번 줄: (model, condition, fold, seed) = {key}가 {seen[key]}번 줄과 중복")
                continue
            seen[key] = i
            rows.append({"line": i, "checkpoint": str(base / vals["checkpoint"]), "model": vals["model"],
                         "condition": vals["condition"], "fold": fold, "seed": seed,
                         "dataset_dir": str(base / vals["dataset_dir"]) if vals["dataset_dir"] else None})
    if problems:
        raise RunsFileError(f"{path}: 실행 목록 오류 {len(problems)}건 (아무것도 실행하지 않았다)\n- " +
                            "\n- ".join(problems))
    return rows


def run_batch(runs_path, splits_dir, out_dir, overwrite=False, log=print):
    """반환: {"done": [줄], "skipped": [줄], "failed": [(줄 번호, 메시지)]}."""
    import libkge_adapter  # kge가 필요하다

    rows = read_runs(runs_path)
    result = {"done": [], "skipped": [], "failed": []}
    for r in rows:
        tag = f"{r['line']}번 줄 {r['model']}/{r['condition']}/fold{r['fold']}_seed{r['seed']}"
        path = run_eval.record_path(out_dir, r["model"], r["condition"], r["fold"], r["seed"], "test")
        if not overwrite and path.exists() and path.with_suffix(".meta.json").exists():
            try:
                existing_matches(path.with_suffix(".meta.json"), r["checkpoint"])
            except (ValueError, OSError) as e:
                msg = f"{type(e).__name__}: {e}"
                result["failed"].append((r["line"], msg))
                log(f"[실패] {tag}: {msg.splitlines()[0]}")
                continue
            result["skipped"].append(r["line"])
            log(f"[건너뜀] {tag}: 같은 체크포인트(sha256 일치)로 만든 결과가 이미 있다 ({path})")
            continue
        try:
            summary = libkge_adapter.evaluate_checkpoint(
                r["checkpoint"], r["model"], splits_dir, r["fold"], r["condition"], r["seed"], "test", out_dir,
                overwrite=overwrite or path.exists() or path.with_suffix(".meta.json").exists(),
                dataset_dir=r["dataset_dir"])
        except Exception as e:  # 한 줄이 실패해도 계속한다
            msg = f"{type(e).__name__}: {e}"
            result["failed"].append((r["line"], msg))
            log(f"[실패] {tag}: {msg.splitlines()[0]}")
            if not isinstance(e, EXPECTED_ERRORS):  # 대조 실패 같은 예상된 오류는 메시지만, 그 밖에는 위치도
                log(traceback.format_exc(limit=3))
            continue
        result["done"].append(r["line"])
        log(f"[완료] {tag}: E1 micro MRR {summary['E1']['mrr_micro']:.4f}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="실행 목록의 LibKGE 체크포인트를 시험 평가")
    ap.add_argument("--runs", required=True, help="runs.tsv (checkpoint, model, condition, fold, seed[, dataset_dir])")
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 결과도 다시 평가")
    args = ap.parse_args(argv)
    try:
        res = run_batch(args.runs, args.splits_dir, args.out_dir, overwrite=args.overwrite)
    except RunsFileError as e:
        print(f"[목록 오류] {e}", file=sys.stderr)
        return 2
    print(f"\n완료 {len(res['done'])}, 건너뜀 {len(res['skipped'])}, 실패 {len(res['failed'])}")
    if res["failed"]:
        print("실패 목록:")
        for line, msg in res["failed"]:
            print(f"  {line}번 줄: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
