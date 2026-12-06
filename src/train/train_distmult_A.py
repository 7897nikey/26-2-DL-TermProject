import torch
from dataset import load_dataset, create_train_loader
from trainer import train_one_epoch  # main의 train.py는 trainer2(R-GCN용)로 바뀌어 DistMult에서 깨진다 (d83f140)
from negative_sampling import build_type_pools, sample_negative_batch
from distmult import DistMult #모델 인코더 구현시 모델 변경
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from adapter import EmbeddingDistMult
from run_eval import validate, plan_early_stopping, evaluate_model

#실험 조건 설정 (실행 방법: python src/train/train_my.py <A|A_prime> <fold 1~5> <seed>)
condition = sys.argv[1]
fold = int(sys.argv[2])
seed = int(sys.argv[3])
if condition not in ("A", "A_prime"):
    raise ValueError(f"A 또는 A_prime만 지원: {condition}")
variant = "keep"                                           # A, A′ 모두 유전자 유지 그래프
sampling_type = "U"
pool_variant = "remove" if condition == "A_prime" else None  # A′ = keep 그래프 + B와 같은 오답 풀(계획서 8절)
print(f"[설정] condition={condition} fold={fold} seed={seed} variant={variant} "
      f"sampling_type={sampling_type} pool_variant={pool_variant}")

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

#실험 설정 값
data_dir = "splits"
num_epochs = 200  # 계획서 3절 최대 에폭
patience = 10     # 계획서 3절 (2 epoch마다 검증)
# 공통 설정 (모든 조건 A, A', B, C, D 공통): 조건 B fold 1에서 valid E1 기준 튜닝 (11/27)
# - lr {0.25, 0.464, 0.8} x dropout {0.2, 0.35}, seed 3개 평균 1위 (valid E1 0.226)
# - 조건 A에서 정상 학습 확인: lr 0.8 → 0.172, lr 0.25 → 0.116 (fold 1, seed 0)
batch_size = 128
embedding_dim = 128
learning_rate = 0.8
entity_dropout = 0.35
relation_dropout = 0.35
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU가 있으면 GPU, 없으면 CPU


dataset = load_dataset(
    data_dir, 
    fold, 
    variant, 
    sampling_type, 
    pool_variant 
)

train_triples = dataset["train_with_inverse"] # 역관계 포함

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



checkpoint_dir = Path("checkpoints/distmult") / condition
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

# 최고 모델로 시험 평가는 한 번만 (README 4절). 같은 파일이 있으면 FileExistsError로 멈춘다.
summary = evaluate_model(eval_model, "distmult", data_dir, fold, condition, seed, "test", "results/eval")
print("시험 평가 저장: results/eval/distmult/%s/fold%d_seed%d_test.tsv" % (condition, fold, seed))
