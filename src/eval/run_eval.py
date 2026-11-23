"""평가 실행기: 모델 하나 × 조건 × fold × seed × split을 평가해 파일로 남기고(evaluate_model),
학습 중 에폭마다 부를 검증 함수(validate)를 제공한다.

주 지표는 E1 micro MRR이다 (docs/data_prep_plan.md 7절). 모델 규약은 adapter.py 맨 위 "모델 담당자 안내".
Python 3.9 호환 (LibKGE 환경: Python 3.9, torch 1.13, numpy<1.24).

학습 팀용: validate()를 학습 루프에 넣는 예시 (src/train/train.py 기준, 예시일 뿐 그 파일은 고치지 않았다)
-----------------------------------------------------------------------------------
    import sys
    sys.path.insert(0, "src/eval")
    from adapter import EmbeddingDistMult
    from run_eval import validate

    # 계획서 5절: 역관계 학습 필수 → train_with_inverse, num_relations=46
    model = DummyModel(num_entities=dataset["num_entities"], num_relations=dataset["num_relations"])
    train_loader = create_train_loader(dataset["train_with_inverse"], batch_size=batch_size)

    best, bad, patience = float("-inf"), 0, 3          # 계획서 3절: 2 epoch마다 검증, patience 3
    for epoch in range(1, num_epochs + 1):
        train_one_epoch(model=model, train_loader=train_loader, ...)
        if epoch % 2 == 0:
            score, summary = validate(EmbeddingDistMult(model), "splits", fold, condition)  # 항상 valid
            if score > best:
                best, bad = score, 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                bad += 1
                if bad >= patience:
                    break

    # 학습이 끝난 뒤 최고 checkpoint를 다시 읽어서 한 번만:
    # evaluate_model(EmbeddingDistMult(model), "distmult", "splits", fold, condition, seed, "test", "results/eval")

- validate()는 split 인자가 없다. 튜닝(early stopping·HPO)에 test가 섞이지 않게 하려는 것이다.
- 두 함수 모두 호출 전 모델의 train/eval 모드를 기억했다가 끝나면 되돌린다.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter  # noqa: E402
import ranking  # noqa: E402
import records  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
META_KEYS = ("model_name", "condition", "fold", "seed", "split", "adapter_info", "summary",
             "manifest_sha256", "git_commit", "git_dirty")


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nan_to_none(x):
    """JSON 표준에 없는 NaN/inf를 null로 (json.dump(allow_nan=False)가 통과하게)."""
    if isinstance(x, float) and not math.isfinite(x):
        assert math.isnan(x), f"inf는 지표에 나올 수 없다: {x}"
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    return x


def read_meta(path):
    """meta.json 읽기. summary의 null(질의가 없는 setting의 지표)을 NaN으로 되돌린다."""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    for metrics in meta.get("summary", {}).values():
        for k, v in metrics.items():
            if v is None:
                metrics[k] = float("nan")
    return meta


def _run(model, splits_dir, fold, condition, split, meta, direction):
    """모드를 기억했다가 되돌리면서 (records, info)를 만든다."""
    was_training = model.training
    try:
        score_fn, info = adapter.make_score_fn(model, splits_dir, fold, condition, direction=direction)
        task = ranking.load_task(splits_dir, fold, split)
        recs = records.rank_queries(score_fn, task, meta)
    finally:
        model.train(was_training)
    return recs, info


def record_path(out_dir, model_name, condition, fold, seed, split):
    return Path(out_dir) / model_name / condition / f"fold{fold}_seed{seed}_{split}.tsv"


def evaluate_model(model, model_name, splits_dir, fold, condition, seed, split, out_dir,
                   direction="inverse", overwrite=False, extra_meta=None):
    """평가해서 {out_dir}/{model_name}/{condition}/fold{fold}_seed{seed}_{split}.tsv 와 .meta.json을 쓴다.

    반환값은 records.summarize 결과 (setting별 지표). 같은 입력이면 두 파일이 바이트 단위로 같다.
    extra_meta: meta.json에 덧붙일 키 (예: 체크포인트 정보). 기본 키와 겹치면 에러.
    meta.json의 NaN은 null로 쓴다 (read_meta가 NaN으로 되돌린다).
    """
    assert split in ("valid", "test"), split
    clash = set(extra_meta or {}) & set(META_KEYS)
    assert not clash, f"extra_meta가 기본 키와 겹친다: {sorted(clash)}"
    path = record_path(out_dir, model_name, condition, fold, seed, split)
    meta_path = path.with_suffix(".meta.json")
    if not overwrite and (path.exists() or meta_path.exists()):
        raise FileExistsError(f"이미 있다 (overwrite=True로 덮어쓰기): {path}")

    meta = {"model": model_name, "condition": condition, "fold": fold, "seed": seed, "split": split}
    recs, info = _run(model, splits_dir, fold, condition, split, meta, direction)
    records.write_records(path, recs)
    summary = records.summarize(records.read_records(path))  # 파일에 쓴 값 그대로 요약

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", "src", "configs")  # 코드만 본다 (docs/의 PDF 등은 무시)
    meta_json = {
        "model_name": model_name, "condition": condition, "fold": fold, "seed": seed, "split": split,
        "adapter_info": info,
        "summary": summary,
        "manifest_sha256": _sha256(Path(splits_dir) / "manifest.json"),
        "git_commit": commit.strip() if commit else "unknown",
        "git_dirty": None if status is None else bool(status.strip()),  # git 실패 시 null
    }
    assert tuple(sorted(meta_json)) == tuple(sorted(META_KEYS))
    meta_json.update(extra_meta or {})
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_nan_to_none(meta_json), f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return summary


def validate(model, splits_dir, fold, condition, direction="inverse"):
    """학습 중 검증. 항상 split="valid", 파일을 쓰지 않는다. (score, summary), score = E1 micro MRR."""
    meta = {"model": "validate", "condition": condition, "fold": fold, "seed": -1, "split": "valid"}
    recs, _info = _run(model, splits_dir, fold, condition, "valid", meta, direction)
    summary = records.summarize(recs)
    return summary["E1"]["mrr_micro"], summary
