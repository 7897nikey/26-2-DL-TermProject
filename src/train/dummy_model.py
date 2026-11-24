import torch
import torch.nn as nn

class DummyModel(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=32, entity_dropout=0.0, relation_dropout=0.0):
        super().__init__()

        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)

        # 학습 중 임베딩 숫자 일부를 무작위로 0으로 지운다 (과적합 방지). model.eval()이면 자동으로 꺼진다
        self.entity_dropout = nn.Dropout(entity_dropout)
        self.relation_dropout = nn.Dropout(relation_dropout)

    def forward(self, triples):
        heads = triples[:, 0]
        relations = triples[:, 1]
        tails = triples[:, 2]

        h = self.entity_dropout(self.entity_embedding(heads))
        r = self.relation_dropout(self.relation_embedding(relations))
        t = self.entity_dropout(self.entity_embedding(tails))

        scores = (h * r * t).sum(dim=1)

        return scores