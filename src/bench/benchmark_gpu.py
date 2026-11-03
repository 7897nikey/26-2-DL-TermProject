"""학교 서버용 1주차 측정: DistMult 한 epoch 예상 시간과 R-GCN full-batch 메모리.

필요: torch, torch_geometric. 데이터는 저장소 루트 data/raw/ 의 공식 Hetionet 파일.
실행 예 (저장소 루트에서):
    python src/bench/benchmark_gpu.py --graph original --model distmult
    python src/bench/benchmark_gpu.py --graph nogene   --model rgcn
측정만 하는 스크립트라 학습 결과(성능)는 의미 없다.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataprep"))
from check_structure import load  # noqa: E402


def load_graph(graph):
    kind, triples = load()
    if graph == "nogene":
        triples = [(s, r, t) for s, r, t in triples if kind[s] != "Gene" and kind[t] != "Gene"]
    # 엣지가 있는 노드만 개체로 둔다 (원논문 Original 45,158개와 같은 기준)
    ents = sorted({x for s, _, t in triples for x in (s, t)})
    rels = sorted({r for _, r, _ in triples})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    h = torch.tensor([e2i[s] for s, _, _ in triples])
    r = torch.tensor([r2i[x] for _, x, _ in triples])
    t = torch.tensor([e2i[x] for _, _, x in triples])
    # 역관계 추가: 관계 수 2배
    h, t, r = torch.cat([h, t]), torch.cat([t, h]), torch.cat([r, r + len(rels)])
    return h, r, t, len(ents), 2 * len(rels)


class RGCNEncoder(nn.Module):
    def __init__(self, num_nodes, num_rels, dim, num_bases):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, dim)
        self.conv1 = RGCNConv(dim, dim, num_rels, num_bases=num_bases)
        self.conv2 = RGCNConv(dim, dim, num_rels, num_bases=num_bases)

    def forward(self, edge_index, edge_type):
        x = torch.relu(self.conv1(self.emb.weight, edge_index, edge_type))
        return self.conv2(x, edge_index, edge_type)


def distmult(x, rel, h, r, t):
    return (x[h] * rel[r] * x[t]).sum(-1)


def step_loss(x, rel, h, r, t, num_nodes, num_neg):
    """균등(유형 비제약) 꼬리 치환 음성 + BCE. 측정용이라 필터링은 생략."""
    pos = distmult(x, rel, h, r, t)
    neg_t = torch.randint(0, num_nodes, (h.numel(), num_neg), device=h.device)
    neg = (x[h].unsqueeze(1) * rel[r].unsqueeze(1) * x[neg_t]).sum(-1)
    bce = nn.functional.binary_cross_entropy_with_logits
    return bce(pos, torch.ones_like(pos)) + bce(neg, torch.zeros_like(neg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", choices=["original", "nogene"], default="original")
    p.add_argument("--model", choices=["distmult", "rgcn"], default="distmult")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--num-neg", type=int, default=113)  # 원논문 설정: 주어 3 + 목적어 110
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--num-bases", type=int, default=8)
    a = p.parse_args()

    dev = torch.device("cuda")
    h, r, t, n_ent, n_rel = load_graph(a.graph)
    h, r, t = h.to(dev), r.to(dev), t.to(dev)
    print(f"[{a.graph}] 개체 {n_ent:,} / 관계(역관계 포함) {n_rel} / 트리플(역관계 포함) {h.numel():,}")

    rel = nn.Parameter(torch.randn(n_rel, a.dim, device=dev) * 0.1)
    if a.model == "distmult":
        emb = nn.Embedding(n_ent, a.dim).to(dev)
        params = list(emb.parameters()) + [rel]
        encode = lambda: emb.weight
    else:
        enc = RGCNEncoder(n_ent, n_rel, a.dim, a.num_bases).to(dev)
        edge_index = torch.stack([h, t])
        params = list(enc.parameters()) + [rel]
        encode = lambda: enc(edge_index, r)
    opt = torch.optim.Adam(params, lr=1e-3)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(a.steps):
        idx = torch.randint(0, h.numel(), (a.batch,), device=dev)
        loss = step_loss(encode(), rel, h[idx], r[idx], t[idx], n_ent, a.num_neg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    per_step = (time.time() - start) / a.steps
    steps_per_epoch = h.numel() / a.batch

    print(f"모델 {a.model}, dim {a.dim}, 음성 {a.num_neg}, 배치 {a.batch}")
    print(f"한 step {per_step * 1000:.1f} ms / epoch당 step {steps_per_epoch:,.0f}개")
    print(f"→ 한 epoch 예상 {per_step * steps_per_epoch / 60:.1f}분")
    print(f"최대 GPU 메모리 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB "
          f"/ 전체 {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    if a.model == "rgcn":
        print("주의: R-GCN은 step마다 전체 그래프를 인코딩한다. 실제 학습은 epoch 정의를 따로 정해야 한다.")


if __name__ == "__main__":
    main()
