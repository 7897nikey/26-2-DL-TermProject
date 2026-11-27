import torch
from dataset import load_dataset, create_train_loader
from trainer import train_one_epoch
from negative_sampling import build_type_pools, sample_negative_batch
from rgcn_distmult import RGCNDistMult  # R-GCN 인코더 + DistMult 디코더
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from adapter import EmbeddingDistMult
from run_eval import validate, plan_early_stopping

#실험 조건 설정
variant = "keep"    
sampling_type = "U"
pool_variant = None
condition = "A"
seed = 0

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

#실험 설정 값
data_dir = "splits"
fold = 1
num_epochs = 2
patience = 3

# R-GCN 관련 설정 (hyperparameter 튜닝 필요)
num_layers = 2
num_bases = 30          # None이면 basis decomposition 없이 관계별 가중치를 따로 학습
encoder_dropout = 0.2 
edge_dropout = 0.5 

# distmult 관련 설정 (hyperparameter 튜닝 필요)
# batch_size, embedding_dim: distmult의 튜닝값 반영
# learning_rate, entity_dropout, relation_dropout은 임시값 설정
batch_size = 128
embedding_dim = 128
learning_rate = 5e-3
weight_decay = 0.0 # AdamW optimizer 사용 시 필요, 먼저 0으로 두고 overfitting이 보인다면 1e-5 ~ 1e-4 시도
entity_dropout = 0.3
relation_dropout = 0.3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


dataset = load_dataset(
    data_dir, 
    fold, 
    variant, 
    sampling_type, 
    pool_variant 
)

train_triples = dataset["train_with_inverse"] # 역관계 포함 dataset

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
    edge_index=train_triples[:, [0, 2]].t().contiguous(),
    edge_type=train_triples[:, 1],
)

# TODO: adapter.py를 R-GCN용으로 수정해야 한다.
# 단일 distMult : model.entity_embedding.weight를 사용한다.
# R-GCN + distmult : model.get_embeddings()의 (z,relation_weight)를 사용한다.

eval_model = EmbeddingDistMult(model)

# Optimizer
optimizer = torch.optim.AdamW( # R-GCN + distmult형식에 적합한 optimizer로 변경
    model.parameters(),       #업데이트 해야할 파라미터만 전달하기 위해 model이 아닌 model.parameters()를 전달
    lr = learning_rate,
    weight_decay= weight_decay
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