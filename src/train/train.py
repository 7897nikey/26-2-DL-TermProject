import torch
from dataset import load_dataset, create_train_loader
from trainer import train_one_epoch
from negative_sampling import build_type_pools, sample_negative_batch
from dummy_model import DummyModel #모델 인코더 구현시 모델 변경


#실험 조건 설정
variant = "keep"
sampling_type = "U"
pool_variant = None

#테스트 실험 설정 값
data_dir = "splits"
fold = 1
batch_size = 8
num_epochs = 2
learning_rate = 0.019739391547314692 #원 논문 재현 당시 사용한 설정값
device = torch.device("cpu")


dataset = load_dataset(
    data_dir, 
    fold, 
    variant, 
    sampling_type, 
    pool_variant 
)

train_triples = dataset["train_with_inverse"] # 역관계 포함 전체 (계획서 5절: 모든 모델이 역관계로 학습)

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

model = DummyModel(
    num_entities=dataset["num_entities"],
    num_relations=dataset["num_relations"], # 역관계 포함 46개 (원래 23 + 역관계 23)
    ).to(device)


optimizer = torch.optim.Adagrad( # 논문 재현 당시 사용한 Optimizer
    model.parameters(),       #업데이트 해야할 파라미터만 전달하기 위해 model이 아닌 model.parameters()를 전달
    lr = learning_rate
)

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
