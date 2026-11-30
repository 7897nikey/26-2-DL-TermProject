import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


# R-GCN encoder 구현
class RGCNEncoder(nn.Module):
    # input : entity_embedding (num_entities, dim) -> output : entity_embedding (num_entities, dim)
    # entity embedding (input features) -> R-GCN layer (convolution) -> 이웃 정보에 영향을 받은 엔티티 표현 z

    #hyperparameter : num_layer, num_bases, dropout
    def __init__(self, num_entities, num_relations, embedding_dim=32,
                 num_layers=2, num_bases=None, dropout=0.0):
        super().__init__()

        # 기존에 distmult가 수행하던 entity_embedding을 R-GCN이 수행 
        # entity_embedding -> R-GCN의 input
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        

        # num_relations는 역관계 포함 개수 (46)
        self.convs = nn.ModuleList([
            RGCNConv(embedding_dim, embedding_dim, num_relations, num_bases=num_bases)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    # entity_embedding에 relation weight에 따른 이웃 노드의 feature를 가중
    def forward(self, edge_index, edge_type):
        x = self.entity_embedding.weight                      # (num_entities, dim)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if i < len(self.convs) - 1:                       # 마지막 레이어는 활성화 없이 출력
                x = F.relu(x)                                 # ReLU로 non-linearity 추가
                x = self.dropout(x)
        return x                                              # (num_entities, dim)

# encoder + decoder 구현
class RGCNDistMult(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=32,
                 entity_dropout=0.0, relation_dropout=0.0,
                 num_layers=2, num_bases=None, encoder_dropout=0.0, edge_dropout=0.0):
        super().__init__()

        self.num_relations = num_relations

        # ---- encoder (R-GCN) ----
        self.encoder = RGCNEncoder(
            num_entities, num_relations, embedding_dim,
            num_layers=num_layers, num_bases=num_bases, dropout=encoder_dropout,
        )

        # ---- decoder (DistMult) ----
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        

        # 기존 DistMult와 동일: 단, 이제 인코더 출력 z를 input으로 사용
        self.entity_dropout = nn.Dropout(entity_dropout)
        self.relation_dropout = nn.Dropout(relation_dropout)
        self.edge_dropout = edge_dropout

        # message passing 그래프. state_dict(checkpoint)에는 저장하지 않는다
        self.register_buffer("edge_index", None, persistent=False)
        self.register_buffer("edge_type", None, persistent=False)

    def set_graph(self, edge_index, edge_type):
        # edge_index: (2, E), edge_type: (E,). 역관계 엣지를 이미 포함한 그래프.
        device = self.relation_embedding.weight.device
        self.edge_index = edge_index.to(device)
        self.edge_type = edge_type.to(device)

    def encode(self):
        edge_index, edge_type = self.edge_index, self.edge_type

        if self.training and self.edge_dropout > 0:
            keep = torch.rand(edge_type.size(0), device=edge_type.device) >= self.edge_dropout
            edge_index, edge_type = edge_index[:, keep], edge_type[keep]

        return self.encoder(edge_index, edge_type)            # (num_entities, dim)

    def decode(self, z, triples):
        heads = triples[:, 0]
        relations = triples[:, 1]
        tails = triples[:, 2]

        h = self.entity_dropout(z[heads])
        r = self.relation_dropout(self.relation_embedding(relations))
        t = self.entity_dropout(z[tails])

        return (h * r * t).sum(dim=1)

    def entity_representations(self):
        """평가 모듈이 한 번 계산해 재사용하는 최종 개체 표현."""
        return self.encode()

    def score_with(self, h, rel_id, t):
        """평가용 모든 head/tail 조합 점수: [B, M]."""
        return (h * self.relation_embedding.weight[rel_id]) @ t.T

    def forward(self, triples, z=None):
        # z가 주어지면 재사용하고, 없으면 그 자리에서 인코딩한다.
        # (인코딩은 batch 당 한번으로 제한)
        if z is None:
            z = self.encode()
        return self.decode(z, triples)
