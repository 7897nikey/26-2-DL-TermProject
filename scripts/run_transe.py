"""TransE 본 학습 (LibKGE, 원논문 하이퍼파라미터) + test 평가 — 조건 하나, fold × seed 전부.

하는 일 (저장소 루트에서, conda 환경 libkge로 실행):
  1. fold마다 LibKGE 데이터셋 만들기: data/libkge/fold{k}-{조건}   (src/eval/libkge_dataset.py, 이미 있으면 그대로)
  2. (fold, seed)마다 설정 파일을 쓰고 LibKGE로 학습: checkpoints/transe/fold{k}-{조건}-seed{s}/
     - 하이퍼파라미터 = configs/replication/hetionet-fold1-nogene-with-inverse-transe.yaml (원논문 No Gene 최적값)
     - 바꾼 것 (계획서 기준, 모든 모델 공통): 검증 = valid E1 micro MRR (libkge_job), 2 epoch마다,
       patience 10, 최대 200 epoch, num_samples s 3 / p 0 / o 110, seed 고정
  3. 끝난 실행 전부를 src/eval/batch.py로 test 평가: results/eval/transe/{조건}/fold{k}_seed{s}_test.tsv (+ meta)

  python scripts/run_transe.py --condition B
  python scripts/run_transe.py --condition B --folds 1 --seeds 0 --max-epochs 4     # 빠른 점검 (결과는 *_smoke)

다시 실행하면 학습이 끝난 (fold, seed)는 건너뛰고, 중간에 끊긴 것은 지우고 처음부터 다시 학습한다.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "src" / "eval" / "libkge_job.py").exists():
    sys.exit("저장소 루트(26-2-DL-TermProject)에서 실행하세요.")

# 순정 LibKGE uniform 샘플링으로 가능한 조건만 (README 2.5: A′·C·D는 커스텀 샘플러 필요)
SUPPORTED = ("A", "B")

# 원논문 하이퍼파라미터 (configs/replication/hetionet-fold1-nogene-with-inverse-transe.yaml 그대로)
PAPER_HP = """\
train:
  type: negative_sampling
  batch_size: 256
  loss: kl
  auto_correct: true
  optimizer:
    default:
      type: Adagrad
      args:
        lr: 0.019739391547314692
  lr_scheduler: ReduceLROnPlateau
  lr_scheduler_args:
    mode: max
    factor: 0.95
    threshold: 0.0001
    patience: 7
negative_sampling:
  sampling_type: uniform
  with_replacement: true
  num_samples: {s: 3, p: 0, o: 110}
  filtering: {s: false, p: false, o: false}
lookup_embedder:
  dim: 256
  initialize: xavier_normal_
  initialize_args:
    xavier_normal_:
      gain: 1.0
  regularize: lp
  regularize_args:
    p: 2
    weighted: false
transe:
  l_norm: 1.0
  entity_embedder:
    dropout: 0.064239545725286
    normalize:
      p: 2.0
    regularize_weight: 1.8529932573437773e-06
  relation_embedder:
    dropout: 0.0006243246607482433
    normalize:
      p: -1.0
    regularize_weight: 1.5290994476527061e-06
"""

# 계획서 검증 (src/eval/libkge/plan_valid.yaml 맨 위 주석과 같은 줄)
PLAN_VALID = """\
modules: [libkge_job]
import: [transe, libkge/plan_valid]
eval.type: plan_e1_valid
valid.split: valid
valid.metric: e1_mrr_micro_valid
valid.metric_max: true
valid.every: 2
valid.last: false
valid.early_stopping.patience: 10
valid.early_stopping.threshold.metric_value: 0.0
train.checkpoint.every: 2
train.checkpoint.keep: 3
"""


def config_text(dataset_dir, condition, fold, seed, max_epochs):
    return (f"job.type: train\njob.device: cuda\n"
            f"dataset.name: {dataset_dir}\nmodel: transe\n"
            f"random_seed: {{default: {seed}, python: {seed}, torch: {seed}, numpy: {seed}}}\n"
            f"train.max_epochs: {max_epochs}\n"
            + PAPER_HP + PLAN_VALID +
            f"user:\n  splits_dir: {ROOT / 'splits'}\n  fold: {fold}\n  condition: {condition}\n")


def finished(run_dir):
    """이 스크립트가 학습을 끝까지 마쳤다고 표시한 폴더인지 (DONE 표시 + checkpoint_best.pt)."""
    return (run_dir / "DONE").exists() and (run_dir / "checkpoint_best.pt").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=SUPPORTED)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-epochs", type=int, default=200)
    args = ap.parse_args()

    smoke = args.max_epochs != 200
    tag = "_smoke" if smoke else ""
    if smoke:
        print(f"[주의] max-epochs {args.max_epochs} (본 학습 200과 다름) — 점검용", flush=True)
    c = args.condition
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src" / "eval"))

    runs = []
    for fold in args.folds:
        ds = ROOT / "data" / "libkge" / f"fold{fold}-{c}"
        if not (ds / "dataset.yaml").exists():
            if ds.exists():
                shutil.rmtree(ds)
            print(f"데이터셋 만들기: {ds}", flush=True)
            subprocess.run([sys.executable, "src/eval/libkge_dataset.py", "--splits-dir", "splits",
                            "--fold", str(fold), "--condition", c, "--out", str(ds)], check=True)
        for seed in args.seeds:
            run_dir = ROOT / f"checkpoints{tag}" / "transe" / f"fold{fold}-{c}-seed{seed}"
            runs.append((fold, seed, run_dir))
            if finished(run_dir):
                print(f"fold {fold} seed {seed}: 학습 끝난 결과가 있어 건너뜀", flush=True)
                continue
            if run_dir.exists():
                print(f"fold {fold} seed {seed}: 끝나지 않은 폴더를 지우고 다시 학습", flush=True)
                shutil.rmtree(run_dir)
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            cfg = run_dir.parent / f"fold{fold}-{c}-seed{seed}.yaml"
            cfg.write_text(config_text(ds, c, fold, seed, args.max_epochs), encoding="utf-8")
            print(f"fold {fold} seed {seed}: 학습 시작 {time.strftime('%H:%M:%S')}", flush=True)
            t0 = time.time()
            subprocess.run(["kge", "start", str(cfg), "--folder", str(run_dir)], env=env, check=True)
            (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")
            print(f"fold {fold} seed {seed}: 학습 끝 {round(time.time() - t0)}초", flush=True)

    # test 평가 (batch.py: 학습 그래프·샘플링 대조 후 평가, 이미 같은 체크포인트로 평가한 줄은 건너뜀)
    runs_tsv = ROOT / f"checkpoints{tag}" / "transe" / f"runs_{c}.tsv"
    with open(runs_tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("checkpoint\tmodel\tcondition\tfold\tseed\n")
        for fold, seed, run_dir in runs:
            f.write(f"{run_dir / 'checkpoint_best.pt'}\ttranse\t{c}\t{fold}\t{seed}\n")
    print("test 평가 시작", flush=True)
    subprocess.run([sys.executable, "src/eval/batch.py", "--runs", str(runs_tsv), "--splits-dir", "splits",
                    "--out-dir", f"results/eval{tag}"], env=env, check=True)
    print("모두 끝", flush=True)


if __name__ == "__main__":
    main()
