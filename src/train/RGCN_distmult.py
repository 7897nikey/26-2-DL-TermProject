import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class RGCNEncoder(nn.Module):
    """엔티티 임베딩(입력 피처) -> R-GCN 레이어 -> 이웃 정보가 섞인 엔티티 표현 z."""

    def __init__(self, num_entities, num_relations, embedding_dim=32,
                 num_layers=2, num_bases=None, dropout=0.0):
        super().__init__()

        # 기존 DistMult의 entity_embedding이 여기로 이동: R-GCN의 0번째 레이어 입력
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)

        # num_relations는 역관계 포함 개수 (46)
        self.convs = nn.ModuleList([
            RGCNConv(embedding_dim, embedding_dim, num_relations, num_bases=num_bases)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_index, edge_type):
        x = self.entity_embedding.weight                      # (num_entities, dim)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if i < len(self.convs) - 1:                       # 마지막 레이어는 활성화 없이 출력
                x = F.relu(x)
                x = self.dropout(x)
        return x                                              # (num_entities, dim)


class RGCNDistMult(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=32,
                 entity_dropout=0.0, relation_dropout=0.0,
                 num_layers=2, num_bases=None, encoder_dropout=0.0, edge_dropout=0.0):
        super().__init__()

        # ---- encoder ----
        self.encoder = RGCNEncoder(
            num_entities, num_relations, embedding_dim,
            num_layers=num_layers, num_bases=num_bases, dropout=encoder_dropout,
        )

        # ---- decoder (DistMult) ----
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)

        # 기존 DistMult와 동일: 단, 이제 인코더 출력 z에 적용된다
        self.entity_dropout = nn.Dropout(entity_dropout)
        self.relation_dropout = nn.Dropout(relation_dropout)

        # 학습 중 message passing 엣지를 무작위로 버리는 비율.
        # 0이면 정답 엣지가 그래프에 그대로 있어 인코더가 답을 보고 점수를 내는 누수가 생긴다
        self.edge_dropout = edge_dropout

        # message passing 그래프. state_dict(checkpoint)에는 저장하지 않는다
        self.register_buffer("edge_index", None, persistent=False)
        self.register_buffer("edge_type", None, persistent=False)

    def set_graph(self, edge_index, edge_type):
        """edge_index: (2, E), edge_type: (E,). 역관계 엣지를 이미 포함한 그래프."""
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

    def forward(self, triples, z=None):
        # z를 넘기면 재사용, 안 넘기면 그 자리에서 인코딩 (인코딩은 비싸므로 배치당 한 번만 하길 권장)
        if z is None:
            z = self.encode()
        return self.decode(z, triples)

    @torch.no_grad()
    def get_embeddings(self):
        """평가용: eval 모드(dropout 꺼짐, 전체 그래프)에서의 최종 엔티티 표현과 관계 임베딩."""
        was_training = self.training
        self.eval()
        z = self.encode()
        self.train(was_training)
        return z, self.relation_embedding.weight.detach()