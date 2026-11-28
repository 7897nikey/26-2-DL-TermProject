import argparse
import torch
from dataset import load_dataset, create_train_loader
from trainer import train_one_epoch
from negative_sampling import build_type_pools, sample_negative_batch
from distmult import DistMult #모델 인코더 구현시 모델 변경
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from adapter import EmbeddingDistMult
from run_eval import validate, plan_early_stopping, evaluate_model

# 조건만 지정하면 그래프와 음성 후보 설정을 함께 선택한다.
parser = argparse.ArgumentParser(description="DistMult 조건별 학습 및 검증")
parser.add_argument("--condition", choices=["A", "A_prime", "B", "C", "D"], default="D")
parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "splits")
parser.add_argument("--checkpoint-dir", type=Path,
                    default=Path(__file__).resolve().parents[2] / "checkpoints" / "distmult")
parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
parser.add_argument("--results-dir", type=Path,
                    default=Path(__file__).resolve().parents[2] / "results" / "eval")
parser.add_argument("--overwrite-results", action="store_true",
                    help="동일 조건·fold·seed의 기존 시험 결과 덮어쓰기")
parser.add_argument("--smoke-test", action="store_true",
                    help="학습 triple 최대 1024개·2 epoch로 전체 흐름 점검 (저장 경로 분리)")
args = parser.parse_args()

if args.smoke_test:
    args.checkpoint_dir = args.checkpoint_dir / "smoke"
    args.results_dir = args.results_dir / "smoke"
    print("SMOKE TEST: 동작 점검 전용이며 본 실험 성능으로 사용하지 않습니다.", flush=True)

# 중복 실행은 긴 학습을 시작하기 전에 발견한다.
result_path = args.results_dir / "distmult" / args.condition / f"fold{args.fold}_seed{args.seed}_test.tsv"
if not args.overwrite_results and (result_path.exists() or result_path.with_suffix(".meta.json").exists()):
    parser.error(f"이미 시험 결과가 있습니다: {result_path} (--overwrite-results로 덮어쓰기)")

condition = args.condition
variant, sampling_type, pool_variant = {
    "A": ("keep", "U", None),
    "A_prime": ("keep", "U", "remove"),
    "B": ("remove", "U", None),
    "C": ("keep", "T", None),
    "D": ("remove", "T", None),
}[condition]
seed = args.seed

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

#실험 설정 값
data_dir = args.data_dir
fold = args.fold
num_epochs = 200  # 테스트용 임시값. 본 실험에서는 계획서 최대 200 epoch로 복원한다.
if args.smoke_test:
    num_epochs = 2
patience = 10     # 계획서 3절 (2 epoch마다 검증)
# 공통 설정 (모든 조건 A, A', B, C, D 공통): 조건 B fold 1에서 valid E1 기준 튜닝 (11/27)
# - lr {0.25, 0.464, 0.8} x dropout {0.2, 0.35}, seed 3개 평균 1위 (valid E1 0.226)
# - 조건 A에서 정상 학습 확인: lr 0.8 → 0.172, lr 0.25 → 0.116 (fold 1, seed 0)
batch_size = 128
embedding_dim = 128
learning_rate = 0.8
entity_dropout = 0.35
relation_dropout = 0.35
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("--device cuda를 요청했지만 CUDA를 사용할 수 없습니다.")
device = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
)
print(f"DistMult: condition={condition}, fold={fold}, seed={seed}, device={device}", flush=True)


dataset = load_dataset(
    data_dir, 
    fold, 
    variant, 
    sampling_type, 
    pool_variant 
)

train_triples = dataset["train_with_inverse"] # 역관계 포함
if args.smoke_test:
    # 앞부분에만 치우치지 않도록 고정 seed로 일부를 선택한다.
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_triples), generator=generator)[:1024]
    train_triples = train_triples[indices]
    print(f"Smoke 학습 triple 수: {len(train_triples)}, epoch 수: {num_epochs}", flush=True)

train_loader = create_train_loader(
    train_triples,
    batch_size=batch_size
)


neg_pool = dataset["neg_pool"]
if sampling_type == "T":
    type_pools = build_type_pools(neg_pool, dataset["entity_to_type"])
    neg_pool = type_pools

# 상자를 처음에 한 번만 device로 옮긴다 (배치마다 옮기면 느림)
if sampling_type == "T":
    neg_pool = {entity_type: pool.to(device) for entity_type, pool in neg_pool.items()}
else:
    neg_pool = neg_pool.to(device)


entity_to_type = dataset["entity_to_type"]

model = DistMult(
    num_entities=dataset["num_entities"],
    num_relations=dataset["num_relations"], # 역관계 포함 46개 (원래 23 + 역관계 23)
    embedding_dim=embedding_dim,
    entity_dropout=entity_dropout,
    relation_dropout=relation_dropout,
    ).to(device)

eval_model = EmbeddingDistMult(model)

optimizer = torch.optim.Adagrad( # 논문 재현 당시 사용한 Optimizer
    model.parameters(),       #업데이트 해야할 파라미터만 전달하기 위해 model이 아닌 model.parameters()를 전달
    lr = learning_rate
)



checkpoint_dir = args.checkpoint_dir / condition
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / f"fold{fold}_seed{seed}_best.pt"
best_score = float("-inf")
validation_scores = []
best_epoch = None

for epoch in range(num_epochs):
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


    print(f"Epoch {epoch+1}: Loss = {train_loss:.4f}")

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
                    "condition": condition,
                    "fold": fold,
                    "seed": seed,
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

# 검증으로 선택한 최고 모델에 대해서만 시험 평가를 한 번 수행한다.
test_summary = evaluate_model(
    eval_model, "distmult", data_dir, fold, condition, seed, "test", args.results_dir,
    overwrite=args.overwrite_results,
    extra_meta={
        "smoke_test": args.smoke_test,
        "training_triples_used": len(train_triples),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "best_epoch": checkpoint["epoch"],
        "best_valid_score": checkpoint["valid_score"],
        "hyperparameters": {
            "batch_size": batch_size,
            "embedding_dim": embedding_dim,
            "learning_rate": learning_rate,
            "entity_dropout": entity_dropout,
            "relation_dropout": relation_dropout,
            "max_epochs": num_epochs,
            "patience": patience,
            "valid_every": 2,
            "optimizer": "Adagrad",
        },
        "sampling_signature": {
            "train_type": "negative_sampling",
            "inverse_mode": "X",
            "num_samples": {"s": 3, "p": 0, "o": 110},
            "filtering": {"s": False, "p": False, "o": False},
        },
    },
)
print(f"Test E1 MRR: {test_summary['E1']['mrr_micro']:.4f}", flush=True)
print(f"시험 결과 저장: {result_path}", flush=True)
