"""R-GCN 인코더 + DistMult 디코더 튜닝 (조건 B, fold 1 기본) — src/train/train2.py와 같은 방식으로 학습.

train2.py와 같은 것: RGCNDistMult, trainer2.train_one_epoch(배치마다 그래프 전체 인코딩), AdamW,
  head 3 / tail 110 음성, 역관계 포함 학습 그래프로 message passing, 2 epoch마다 valid E1 검증,
  plan_early_stopping(patience)로 멈춤.
train2.py와 다른 것: 평가 연결부. train2.py는 모델을 그대로 validate에 넘기는데, 평가 규약
  (entity_representations, score_with — src/eval/adapter.py 맨 위)이 모델에 없어서 검증에서 멈춘다.
  여기서는 RGCNEval로 감싸서 넘긴다: 개체 표현 = 학습 그래프로 인코더를 한 번 돌린 z (edge dropout 없음).
체크포인트는 저장하지 않는다 (튜닝 점수만 TSV로).

저장소 루트에서 (conda 환경 hetkg):
  python scripts/tune_rgcn.py --lrs 0.001,0.005 --drops 0.3 --max-epochs 4 --out rgcn_speed.tsv   # 속도 측정
결과 TSV에는 epoch당 학습 시간(sec_per_epoch)과 검증 1번 시간(sec_per_valid)도 남긴다.
같은 설정이 이미 ok로 있으면 건너뛴다 (중간에 끊겨도 다시 실행하면 이어서).
"""
import argparse
import csv
import itertools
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
from negative_sampling import sample_negative_batch  # noqa: E402
from RGCN_distmult import RGCNDistMult  # noqa: E402
from run_eval import validate, plan_early_stopping  # noqa: E402

CONDITIONS = {"A": ("keep", "U", None), "B": ("remove", "U", None)}
COLS = ["condition", "fold", "seed", "lr", "drop", "enc_drop", "edge_drop", "layers", "bases", "dim", "batch",
        "best_valid_e1", "best_epoch", "last_epoch", "early_stopped", "sec_per_epoch", "sec_per_valid",
        "seconds", "status"]


class RGCNEval:
    """RGCNDistMult를 평가 규약(src/eval/adapter.py 맨 위)에 맞춰 감싼다."""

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
        # 평가 쪽(make_score_fn)이 eval()을 부른 뒤 호출 → edge dropout·dropout 없이 학습 그래프 전체로 인코딩
        return self.model.encode()

    def score_with(self, h, rel_id, t):
        r = self.model.relation_embedding.weight[rel_id]
        return (h * r) @ t.T  # DistMult 디코더 (decode와 같은 식, 평가 때는 dropout 없음)


def run(cfg, args, device):
    condition, fold, seed, lr, drop, enc_drop, edge_drop = cfg
    variant, sampling_type, pool_variant = CONDITIONS[condition]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset = load_dataset("splits", fold, variant, sampling_type, pool_variant)
    train_triples = dataset["train_with_inverse"]
    loader = create_train_loader(train_triples, batch_size=args.batch)
    neg_pool = dataset["neg_pool"].to(device)

    model = RGCNDistMult(num_entities=dataset["num_entities"], num_relations=dataset["num_relations"],
                         embedding_dim=args.dim, entity_dropout=drop, relation_dropout=drop,
                         num_layers=args.layers, num_bases=args.bases, encoder_dropout=enc_drop,
                         edge_dropout=edge_drop).to(device)
    model.set_graph(edge_index=train_triples[:, [0, 2]].t().contiguous(), edge_type=train_triples[:, 1])
    wrapped = RGCNEval(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    scores, best, best_epoch, stopped, last = [], float("-inf"), None, False, 0
    t_train = t_valid = 0.0
    n_valid = 0
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model=model, train_loader=loader, optimizer=opt,
                               negative_sampler=sample_negative_batch, device=device,
                               sampling_type=sampling_type, neg_pool=neg_pool,
                               entity_to_type=dataset["entity_to_type"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0
        last = epoch
        if epoch % 2 == 0:
            t0 = time.time()
            score, _ = validate(wrapped, "splits", fold, condition)
            t_valid += time.time() - t0
            n_valid += 1
            scores.append(score)
            print(f"    epoch {epoch}: loss {loss:.4f}, valid E1 {score:.4f}, "
                  f"학습 {t_train / epoch:.1f}초/epoch", flush=True)
            if score > best:
                best, best_epoch = score, epoch
            _, _, stopped = plan_early_stopping(scores, args.patience)
            if stopped:
                break
    return dict(best_valid_e1=f"{best:.4f}", best_epoch=best_epoch, last_epoch=last, early_stopped=stopped,
                sec_per_epoch=f"{t_train / last:.1f}", sec_per_valid=f"{t_valid / max(n_valid, 1):.1f}")


def floats(s):
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="B", choices=sorted(CONDITIONS))
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lrs", type=floats, default=[0.005])
    ap.add_argument("--drops", type=floats, default=[0.3], help="entity·relation dropout (같은 값)")
    ap.add_argument("--enc-drops", type=floats, default=[0.2])
    ap.add_argument("--edge-drops", type=floats, default=[0.5])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--bases", type=int, default=30)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["status"] == "ok":
                    done.add((r["condition"], r["fold"], r["seed"], r["lr"], r["drop"], r["enc_drop"],
                              r["edge_drop"], r["layers"], r["bases"], r["dim"], r["batch"]))
    else:
        out.write_text("\t".join(COLS) + "\n", encoding="utf-8")

    grid = list(itertools.product(args.lrs, args.drops, args.enc_drops, args.edge_drops))
    print(f"device {device}, {len(grid)}개 설정, 조건 {args.condition} fold {args.fold} seed {args.seed}, "
          f"batch {args.batch}, dim {args.dim}, layers {args.layers}, bases {args.bases}", flush=True)
    for i, (lr, drop, enc, edge) in enumerate(grid, 1):
        key = (args.condition, str(args.fold), str(args.seed), str(lr), str(drop), str(enc), str(edge),
               str(args.layers), str(args.bases), str(args.dim), str(args.batch))
        if key in done:
            print(f"[{i}/{len(grid)}] 이미 있음, 건너뜀: {key}", flush=True)
            continue
        print(f"[{i}/{len(grid)}] lr={lr} drop={drop} enc_drop={enc} edge_drop={edge}", flush=True)
        t0 = time.time()
        try:
            res, status = run((args.condition, args.fold, args.seed, lr, drop, enc, edge), args, device), "ok"
        except Exception as e:  # 한 설정이 실패해도(예: 메모리 부족) 다음 설정으로
            print(f"    실패: {type(e).__name__}: {e}", flush=True)
            res, status = {}, f"fail:{type(e).__name__}"
            if device.type == "cuda":
                torch.cuda.empty_cache()
        row = dict(condition=args.condition, fold=args.fold, seed=args.seed, lr=lr, drop=drop, enc_drop=enc,
                   edge_drop=edge, layers=args.layers, bases=args.bases, dim=args.dim, batch=args.batch,
                   seconds=round(time.time() - t0), status=status, **res)
        with open(out, "a", encoding="utf-8") as f:
            f.write("\t".join(str(row.get(c, "")) for c in COLS) + "\n")
        print(f"[{i}/{len(grid)}] 끝: {row.get('best_valid_e1', '-')} (epoch {row.get('best_epoch', '-')}), "
              f"{row['seconds']}초", flush=True)
    print("모두 끝", flush=True)


if __name__ == "__main__":
    main()
