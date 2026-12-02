import argparse
import json
import time
import torch
from dataset import load_dataset, create_train_loader
from trainer2 import train_one_epoch
from negative_sampling import build_type_pools, sample_negative_batch
from rgcn_D_model import RGCNDistMult  # R-GCN 인코더 + DistMult 디코더 import
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from run_eval import validate, plan_early_stopping, evaluate_model

#실험 조건 설정
parser = argparse.ArgumentParser(description="R-GCN + DistMult 학습·검증 점검")
parser.add_argument("--condition", choices=["A", "B", "C", "D"], default="D")
parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--smoke-test", action="store_true")
parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
parser.add_argument("--results-dir", type=Path,
                    default=Path(__file__).resolve().parents[2] / "results" / "eval")
parser.add_argument("--overwrite-results", action="store_true",
                    help="기존 시험 결과 덮어쓰기")
args = parser.parse_args()
test_result_path = (args.results_dir / "rgcn_distmult" / args.condition
                    / f"fold{args.fold}_seed{args.seed}_test.tsv")
if not args.smoke_test and not args.overwrite_results:
    if test_result_path.exists() or test_result_path.with_suffix(".meta.json").exists():
        parser.error(f"이미 시험 결과가 있습니다: {test_result_path} (--overwrite-results로 덮어쓰기)")
condition = args.condition
variant = "keep" if condition in ("A", "C") else "remove"
sampling_type = "U" if condition in ("A", "B") else "T"
pool_variant = None
seed = args.seed
started = time.perf_counter()

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

#실험 설정 값
repo_root = Path(__file__).resolve().parents[2]
data_dir = repo_root / "splits"
fold = args.fold
num_epochs = 2 if args.smoke_test else 200
patience = 10

# 팀 공통 설정: B fold 1의 valid E1 기준 하이퍼파라미터 튜닝 결과
num_layers = 2
num_bases = 30          # None이면 basis decomposition 없이 관계별 가중치를 따로 학습
encoder_dropout = 0.2 
edge_dropout = 0.5 

# R-GCN + DistMult 공통 설정 (모든 조건에 동일 적용)
batch_size = 4096
embedding_dim = 128
learning_rate = 0.001
weight_decay = 0.0 # AdamW optimizer 사용 시 필요, 먼저 0으로 두고 overfitting이 보인다면 1e-5 ~ 1e-4 시도
entity_dropout = 0.1
relation_dropout = 0.1
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA를 사용할 수 없습니다.")
device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                      if args.device == "auto" else args.device)
print(f"RGCN: {condition=}, {fold=}, {seed=}, {device=}, smoke={args.smoke_test}", flush=True)


dataset = load_dataset(
    data_dir, 
    fold, 
    variant, 
    sampling_type, 
    pool_variant 
)

train_triples = dataset["train_with_inverse"] # 역관계 포함 dataset
graph_triples = train_triples
if args.smoke_test:
    # 학습 배치만 축소한다. 메시지 전달 그래프와 검증 후보는 실제 조건 그대로 둔다.
    indices = torch.randperm(len(train_triples), generator=torch.Generator().manual_seed(seed))[:128]
    train_triples = train_triples[indices]

train_loader = create_train_loader(
    train_triples,
    batch_size=batch_size
)


neg_pool = dataset["neg_pool"]

if sampling_type == "T":
    type_pools = build_type_pools(neg_pool, dataset["entity_to_type"])
    neg_pool = type_pools

if sampling_type == "T":
    neg_pool = {entity_type: pool.to(device) for entity_type, pool in neg_pool.items()}
else:
    neg_pool = neg_pool.to(device)


entity_to_type = dataset["entity_to_type"]

model = RGCNDistMult(
    num_entities=dataset["num_entities"],
    num_relations=dataset["num_relations"], # 역관계 포함 46개 (원래 23 + 역관계 23)
    embedding_dim=embedding_dim,
    entity_dropout=entity_dropout,
    relation_dropout=relation_dropout,
    num_layers=num_layers,
    num_bases=num_bases,
    encoder_dropout=encoder_dropout,
    edge_dropout=edge_dropout,
    ).to(device)

# message passing 그래프: 학습 triple(역관계 포함)을 그대로 사용. device로 한 번만 옮긴다
model.set_graph(
    edge_index=graph_triples[:, [0, 2]].t().contiguous(),
    edge_type=graph_triples[:, 1],
)

# 모델이 entity_representations / score_with 평가 규약을 직접 구현한다.

eval_model = model

# Optimizer
optimizer = torch.optim.AdamW( # R-GCN + distmult형식에 적합한 optimizer로 변경
    model.parameters(),       #업데이트 해야할 파라미터만 전달하기 위해 model이 아닌 model.parameters()를 전달
    lr = learning_rate,
    weight_decay= weight_decay
)



checkpoint_dir = repo_root / "checkpoints" / "RGCN_distmult"
if args.smoke_test:
    checkpoint_dir = checkpoint_dir / "smoke"
checkpoint_dir = checkpoint_dir / condition
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / f"fold{fold}_seed{seed}_best.pt"
best_score = float("-inf")
validation_scores = []
best_epoch = None

for epoch in range(num_epochs):
    epoch_start = time.perf_counter()
    train_loss = train_one_epoch(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        negative_sampler=sample_negative_batch,
        device=device,
        sampling_type=sampling_type,
        neg_pool=neg_pool,
        entity_to_type=entity_to_type
    )


    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Epoch {epoch+1}: Loss = {train_loss:.4f}, seconds={time.perf_counter()-epoch_start:.2f}", flush=True)

    # 2 epoch마다 검증하고 E1 micro MRR이 가장 높은 모델을 저장한다.
    if (epoch + 1) % 2 == 0:
        valid_score, summary = validate(
            eval_model, data_dir, fold, condition
        )
        print(f"Valid E1 MRR: {valid_score:.4f}")
        validation_scores.append(valid_score)

        if valid_score > best_score:
            best_score = valid_score
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "valid_score": valid_score,
                },
                checkpoint_path,
            )
            print(f"최고 모델 저장: {checkpoint_path}")

        # 평가 모듈과 동일한 patience 판정 규칙을 사용한다.
        _, _, stopped_early = plan_early_stopping(validation_scores, patience)
        if stopped_early:
            print(f"Early stopping: epoch {epoch + 1}, 최고 epoch {best_epoch}")
            break

# 이번 실행에서 저장한 최고 모델을 불러온다. 과거 실행 파일은 대신 읽지 않는다.
if best_epoch is None:
    raise RuntimeError("최고 checkpoint가 없습니다. num_epochs를 2 이상으로 설정하고 검증 점수를 확인하세요.")

checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(
    f"최고 모델 로드: epoch {checkpoint['epoch']}, "
    f"Valid E1 MRR {checkpoint['valid_score']:.4f}"
)

# 재로딩 후에도 동일한 검증 점수가 나오는지 확인한다. 튜닝 중 test는 사용하지 않는다.
if args.smoke_test:
    reloaded_score, _ = validate(model, data_dir, fold, condition)
    if abs(reloaded_score - checkpoint["valid_score"]) > 1e-8:
        raise RuntimeError("checkpoint 재로딩 후 검증 점수가 다릅니다.")
    result_dir = repo_root / "results" / "rgcn_smoke" / condition
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"fold{fold}_seed{seed}.json"
    result = {
        "smoke_test": True, "condition": condition, "fold": fold, "seed": seed,
        "training_triples": len(train_triples), "graph_edges": len(graph_triples),
        "valid_e1_mrr": reloaded_score, "checkpoint_roundtrip": True,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"SMOKE PASS: {result_path}", flush=True)
else:
    # 검증으로 선택한 모델을 재로딩한 뒤 test를 한 번만 평가한다.
    test_summary = evaluate_model(
        model, "rgcn_distmult", data_dir, fold, condition, seed, "test", args.results_dir,
        overwrite=args.overwrite_results,
        extra_meta={
            "checkpoint_path": str(checkpoint_path.resolve()),
            "best_epoch": checkpoint["epoch"],
            "best_valid_score": checkpoint["valid_score"],
            "smoke_test": False,
            "training_triples_used": len(train_triples),
            "graph_edges": len(graph_triples),
            "hyperparameters": {
                "batch_size": batch_size, "embedding_dim": embedding_dim,
                "learning_rate": learning_rate, "optimizer": "AdamW",
                "weight_decay": weight_decay,
                "entity_dropout": entity_dropout, "relation_dropout": relation_dropout,
                "num_layers": num_layers, "num_bases": num_bases,
                "encoder_dropout": encoder_dropout, "edge_dropout": edge_dropout,
                "max_epochs": num_epochs, "patience": patience, "valid_every": 2,
            },
            "sampling_signature": {
                "train_type": "negative_sampling", "inverse_mode": "X",
                "num_samples": {"s": 3, "p": 0, "o": 110},
                "filtering": {"s": False, "p": False, "o": False},
            },
        },
    )
    print(f"Test E1 MRR: {test_summary['E1']['mrr_micro']:.4f}", flush=True)
    print(f"시험 결과 저장: {test_result_path}", flush=True)
