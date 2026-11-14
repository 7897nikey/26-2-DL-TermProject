import torch
import torch.nn as nn

class DummyModel(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=32):
        super().__init__()

        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)

    def forward(self, triples):
        heads = triples[:, 0]
        relations = triples[:, 1]
        tails = triples[:, 2]

        h = self.entity_embedding(heads)
        r = self.relation_embedding(relations)
        t = self.entity_embedding(tails)

        scores = (h * r * t).sum(dim=1)

        return scores