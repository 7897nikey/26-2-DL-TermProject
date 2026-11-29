"""B 조건 DistMult 하이퍼파라미터 튜닝 (train.py와 같은 학습 절차, 체크포인트는 저장하지 않음).

저장소 루트에서: python scripts/tune_b.py --lrs 0.25,0.464,0.8 --dims 128 --drops 0.2,0.35 --seed 0 --out tune.tsv
조건 A 확인은 아래 VARIANT, CONDITION을 \"keep\", \"A\"로 바꿔 실행했다 (results/tuning/check_A*.tsv)."""
import argparse, itertools, sys, time, traceback
from pathlib import Path
import torch

REPO = Path.cwd()  # 저장소 루트에서 실행
if not (REPO / "src" / "train" / "train.py").exists():
    sys.exit("저장소 루트(26-2-DL-TermProject)에서 실행하세요.")
sys.path.insert(0, str(REPO / "src" / "train"))
sys.path.insert(0, str(REPO / "src" / "eval"))
from dataset import load_dataset, create_train_loader
from trainer import train_one_epoch
from negative_sampling import sample_negative_batch
from distmult import DistMult
from adapter import EmbeddingDistMult
from run_eval import validate, plan_early_stopping

SPLITS = str(REPO / "splits")
VARIANT, CONDITION, SAMPLING = "remove", "B", "U"
COLS = ["fold", "seed", "lr", "dim", "batch", "dropout", "best_valid_e1", "best_epoch",
        "last_epoch", "early_stopped", "seconds", "status"]

def run_one(fold, seed, lr, dim, batch, drop, max_epochs, patience, device):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ds = load_dataset(SPLITS, fold, VARIANT, SAMPLING, None)
    loader = create_train_loader(ds["train_with_inverse"], batch_size=batch)
    neg_pool = ds["neg_pool"].to(device)
    model = DistMult(num_entities=ds["num_entities"], num_relations=ds["num_relations"],
                     embedding_dim=dim, entity_dropout=drop, relation_dropout=drop).to(device)
    opt = torch.optim.Adagrad(model.parameters(), lr=lr)
    ev = EmbeddingDistMult(model)
    scores, best, best_ep, stopped, ep, t0 = [], float("-inf"), None, False, 0, time.time()
    for epoch in range(max_epochs):
        ep = epoch + 1
        loss = train_one_epoch(model=model, train_loader=loader, optimizer=opt,
                               negative_sampler=sample_negative_batch, device=device,
                               sampling_type=SAMPLING, neg_pool=neg_pool,
                               entity_to_type=ds["entity_to_type"])
        if ep % 2 == 0:
            s, _ = validate(ev, SPLITS, fold, CONDITION)
            scores.append(s)
            if s > best:
                best, best_ep = s, ep
            print(f"    epoch {ep:3d}  loss {loss:.4f}  valid E1 {s:.4f}", flush=True)
            if plan_early_stopping(scores, patience)[2]:
                stopped = True
                break
    return best, best_ep, ep, stopped, time.time() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", default="0.1,0.25,0.464,0.8")
    ap.add_argument("--dims", default="128,256")
    ap.add_argument("--drops", default="0.0,0.2,0.35")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines()[1:]:
            f = line.split("\t")
            if f[-1] == "ok":
                done.add((float(f[2]), int(f[3]), float(f[5])))
    else:
        out.write_text("\t".join(COLS) + "\n")
    grid = list(itertools.product([float(x) for x in a.lrs.split(",")],
                                  [int(x) for x in a.dims.split(",")],
                                  [float(x) for x in a.drops.split(",")]))
    for i, (lr, dim, drop) in enumerate(grid, 1):
        if (lr, dim, drop) in done:
            print(f"[{i}/{len(grid)}] skip lr={lr} dim={dim} drop={drop} (already done)", flush=True)
            continue
        print(f"[{i}/{len(grid)}] lr={lr} dim={dim} drop={drop}", flush=True)
        try:
            best, best_ep, last, stopped, sec = run_one(a.fold, a.seed, lr, dim, a.batch, drop,
                                                        a.max_epochs, a.patience, device)
            row = [a.fold, a.seed, lr, dim, a.batch, drop, f"{best:.4f}", best_ep, last,
                   stopped, f"{sec:.0f}", "ok"]
        except Exception:
            traceback.print_exc()
            row = [a.fold, a.seed, lr, dim, a.batch, drop, "", "", "", "", "", "error"]
        with out.open("a") as fh:
            fh.write("\t".join(str(x) for x in row) + "\n")
        print(f"  -> {row}", flush=True)

if __name__ == "__main__":
    main()
