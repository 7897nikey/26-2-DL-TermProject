"""R-GCN 인코더 + DistMult 디코더 본 학습 + test 평가 (조건 하나, fold × seed 전부).

src/train/train2.py와 같은 방식으로 학습한다 (RGCNDistMult, trainer2, AdamW, 학습 그래프로 message passing).
하이퍼파라미터는 B fold 1 튜닝으로 정한 R-GCN 공통 설정 (아래 HP).
평가 연결부는 tune_rgcn.py와 같은 RGCNEval (개체 표현 = 학습 그래프로 인코더를 한 번 돌린 z).
학습이 끝나면 최고 체크포인트(valid E1 기준)를 불러 평가 코드의 evaluate_model로 test를 한 번만 평가한다.

저장소 루트에서 실행한다:
  python scripts/run_rgcn_main.py --condition B                    # fold 1~5 × seed 0,1,2
  python scripts/run_rgcn_main.py --condition B --folds 1 --seeds 0 --max-epochs 2   # 빠른 점검

- 체크포인트: checkpoints/rgcn/{조건}/fold{k}_seed{s}_best.pt
- test 결과:  results/eval/rgcn/{조건}/fold{k}_seed{s}_test.tsv (+ .meta.json)
- 요약:       results/main_rgcn_{조건}.tsv  (실행마다 한 줄)
- test 결과 파일이 이미 있는 (fold, seed)는 건너뛴다 → 중간에 끊겨도 다시 실행하면 이어서 한다.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "src" / "train" / "train2.py").exists():
    sys.exit("저장소 루트(26-2-DL-TermProject)에서 실행하세요.")
sys.path.insert(0, str(ROOT / "src" / "train"))
sys.path.insert(0, str(ROOT / "src" / "eval"))

import torch  # noqa: E402
from dataset import load_dataset, create_train_loader  # noqa: E402
from trainer2 import train_one_epoch  # noqa: E402
from negative_sampling import build_type_pools, sample_negative_batch  # noqa: E402
from RGCN_distmult import RGCNDistMult  # noqa: E402
from run_eval import validate, plan_early_stopping, evaluate_model, record_path  # noqa: E402

# 조건 → (학습 그래프, 샘플링, 음성 상자). A'는 유지 그래프 + 제거 조건의 음성 상자 (계획서)
CONDITIONS = {
    "A": ("keep", "U", None),
    "B": ("remove", "U", None),
    "C": ("keep", "T", None),
    "D": ("remove", "T", None),
    "A_prime": ("keep", "U", "remove"),
}

# R-GCN 공통 설정 (B fold 1 튜닝, 2026-11-29): lr {0.001,0.003,0.01} x dropout {0.0,0.05,0.1,0.2,0.35}
HP = dict(num_epochs=200, patience=10, batch_size=4096, embedding_dim=128, learning_rate=0.001,
          weight_decay=0.0, entity_dropout=0.1, relation_dropout=0.1, num_layers=2, num_bases=30,
          encoder_dropout=0.2, edge_dropout=0.5)
DATA_DIR = "splits"
MODEL_NAME = "rgcn"
COLS = ["condition", "fold", "seed", "best_epoch", "valid_e1", "last_epoch", "early_stopped",
        "test_e1_mrr", "test_e2_mrr", "test_e3_mrr", "seconds"]



class RGCNEval:
    """RGCNDistMult를 평가 규약(src/eval/adapter.py 맨 위)에 맞춰 감싼다 (tune_rgcn.py와 같음)."""

    def __init__(self, model):
        self.model = model

    @property
    def num_relations(self):
        return self.model.num_relations

    @property
    def training(self):
        return self.model.training

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def entity_representations(self):
        return self.model.encode()  # eval 모드: edge dropout·dropout 없이 학습 그래프 전체로 인코딩

    def score_with(self, h, rel_id, t):
        r = self.model.relation_embedding.weight[rel_id]
        return (h * r) @ t.T


def run_one(condition, fold, seed, num_epochs, device, results_dir):
    variant, sampling_type, pool_variant = CONDITIONS[condition]

    # ---- 여기부터 train2.py와 같은 순서 ----
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset = load_dataset(DATA_DIR, fold, variant, sampling_type, pool_variant)
    train_loader = create_train_loader(dataset["train_with_inverse"], batch_size=HP["batch_size"])

    neg_pool = dataset["neg_pool"]
    if sampling_type == "T":
        neg_pool = build_type_pools(neg_pool, dataset["entity_to_type"])
        neg_pool = {t: p.to(device) for t, p in neg_pool.items()}
    else:
        neg_pool = neg_pool.to(device)
    entity_to_type = dataset["entity_to_type"]

    model = RGCNDistMult(num_entities=dataset["num_entities"], num_relations=dataset["num_relations"],
                         embedding_dim=HP["embedding_dim"], entity_dropout=HP["entity_dropout"],
                         relation_dropout=HP["relation_dropout"], num_layers=HP["num_layers"],
                         num_bases=HP["num_bases"], encoder_dropout=HP["encoder_dropout"],
                         edge_dropout=HP["edge_dropout"]).to(device)
    train_triples = dataset["train_with_inverse"]  # message passing 그래프 = 학습 트리플(역관계 포함)만 (누출 없음)
    model.set_graph(edge_index=train_triples[:, [0, 2]].t().contiguous(), edge_type=train_triples[:, 1])
    eval_model = RGCNEval(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=HP["learning_rate"], weight_decay=HP["weight_decay"])

    ckpt_dir = Path("checkpoints") / MODEL_NAME / condition
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"fold{fold}_seed{seed}_best.pt"
    best_score, best_epoch, scores = float("-inf"), None, []
    stopped, last_epoch = False, 0

    for epoch in range(num_epochs):
        loss = train_one_epoch(model=model, train_loader=train_loader, optimizer=optimizer,
                               negative_sampler=sample_negative_batch, device=device,
                               sampling_type=sampling_type, neg_pool=neg_pool, entity_to_type=entity_to_type)
        last_epoch = epoch + 1
        if (epoch + 1) % 2 == 0:
            score, _ = validate(eval_model, DATA_DIR, fold, condition)
            scores.append(score)
            print(f"  epoch {epoch + 1}: loss {loss:.4f}, valid E1 {score:.4f}", flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch + 1
                torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(), "valid_score": score}, ckpt_path)
            _, _, stopped = plan_early_stopping(scores, HP["patience"])
            if stopped:
                break
    if best_epoch is None:
        raise RuntimeError("최고 checkpoint가 없습니다 (max-epochs를 2 이상으로).")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    # ---- 학습 끝. 아래는 test 평가 (한 번만) ----

    extra = {"checkpoint": str(ckpt_path), "best_epoch": best_epoch, "valid_e1_mrr_micro": best_score,
             "last_epoch": last_epoch, "early_stopped": bool(stopped), "hparams": HP}
    summary = evaluate_model(eval_model, MODEL_NAME, DATA_DIR, fold, condition, seed, "test", results_dir,
                             extra_meta=extra)
    return best_epoch, best_score, last_epoch, stopped, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-epochs", type=int, default=HP["num_epochs"],
                    help="빠른 점검용. 본 학습은 기본값(200)으로")
    ap.add_argument("--results-dir", default="results/eval")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.max_epochs != HP["num_epochs"]:
        print(f"[주의] max-epochs {args.max_epochs} (본 학습 설정 {HP['num_epochs']}과 다름) — 점검용", flush=True)
        args.results_dir = args.results_dir.rstrip("/") + "_smoke"
    summary_path = Path("results") / (f"main_rgcn_{args.condition}.tsv" if not args.results_dir.endswith("_smoke")
                                      else f"main_rgcn_{args.condition}_smoke.tsv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not summary_path.exists():
        summary_path.write_text("\t".join(COLS) + "\n", encoding="utf-8")

    runs = [(f, s) for f in args.folds for s in args.seeds]
    print(f"조건 {args.condition}, {len(runs)}번 실행, device {device}, 설정 {HP}", flush=True)
    for i, (fold, seed) in enumerate(runs, 1):
        if record_path(args.results_dir, MODEL_NAME, args.condition, fold, seed, "test").exists():
            print(f"[{i}/{len(runs)}] fold {fold} seed {seed}: test 결과가 이미 있어 건너뜀", flush=True)
            continue
        print(f"[{i}/{len(runs)}] fold {fold} seed {seed} 시작 {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        best_epoch, valid, last, stopped, summ = run_one(args.condition, fold, seed, args.max_epochs,
                                                         device, args.results_dir)
        sec = round(time.time() - t0)
        row = [args.condition, fold, seed, best_epoch, f"{valid:.4f}", last, stopped,
               f"{summ['E1']['mrr_micro']:.4f}", f"{summ['E2']['mrr_micro']:.4f}",
               f"{summ['E3']['mrr_micro']:.4f}", sec]
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("\t".join(map(str, row)) + "\n")
        print(f"[{i}/{len(runs)}] 끝: 최고 epoch {best_epoch} (valid E1 {valid:.4f}), 멈춘 epoch {last}, "
              f"test E1 {summ['E1']['mrr_micro']:.4f}, {sec}초", flush=True)
    print("모두 끝", flush=True)


if __name__ == "__main__":
    main()
