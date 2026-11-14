import torch
from torch.utils.data import DataLoader, TensorDataset

from trainer import train_one_epoch
from negative_sampling import sample_negative_batch
from dummy_model import DummyModel

# 1. 테스트 데이터
positive_triples = torch.tensor([
    [0, 0, 2],
    [1, 0, 3]
], dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(positive_triples),
    batch_size=2,
    shuffle=True
)

entity_to_type = {
    0: "Compound",
    1: "Compound",
    2: "Disease",
    3: "Disease",
    4: "Disease"
}

neg_pool_U = torch.tensor([0, 1, 2, 3, 4])
neg_pool_T = torch.tensor([0, 1, 2, 3, 4])

known_positives = {
    (0, 0, 2),
    (1, 0, 3)
}

# 2. 모델과 Optimizer
device = torch.device("cpu")

model = DummyModel(
    num_entities=5,
    num_relations=1,
    embedding_dim=8
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 3. 한 Epoch 학습
loss = train_one_epoch(
    model=model,
    train_loader=train_loader,
    optimizer=optimizer,
    negative_sampler=sample_negative_batch,
    device=device,
    sampling_type="T",
    neg_pool_U=neg_pool_U,
    neg_pool_T=neg_pool_T,
    entity_to_type=entity_to_type,
    known_positives=known_positives,
    k=2
)

print("Train loss:", loss)