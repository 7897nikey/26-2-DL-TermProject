"""Hetionet v1.0 구조 점검: 유전자 제거 시 엣지·고립 노드·음성 후보 구성이 어떻게 바뀌는지 센다.

GPU 없이 표준 라이브러리만으로 돈다. 원논문(Ratajczak et al., 2022)의 전처리 데이터가 아니라
공식 Hetionet 원본 기준이므로, 원논문 수치(Original 45,158 entities 등)와는 다를 수 있다.
"""
import collections
import gzip
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "raw"
GENE = "Gene"


# Hetionet 원본 읽기는 여기 한 곳에서만 한다 (다른 스크립트는 import해서 씀)
def load_kinds():
    """노드 ID → 유형 (Compound, Disease, Gene, ...)"""
    kind = {}
    with open(DATA / "hetionet-v1.0-nodes.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            node_id, _, k = line.rstrip("\n").split("\t")
            kind[node_id] = k
    return kind


def load():
    """(노드 유형, 엣지 목록 [(머리, 관계, 꼬리)]). 역관계 미포함."""
    kind = load_kinds()
    edges = []
    with gzip.open(DATA / "hetionet-v1.0-edges.sif.gz", "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            s, r, t = line.rstrip("\n").split("\t")
            edges.append((s, r, t))
    return kind, edges


def degree_by_node(edges):
    deg = collections.Counter()
    for s, _, t in edges:
        deg[s] += 1
        deg[t] += 1
    return deg


def pct(a, b):
    return f"{a:,} ({100 * a / b:.1f}%)" if b else "0"


def pool_composition(nodes, kind, label):
    c = collections.Counter(kind[n] for n in nodes)
    total = len(nodes)
    print(f"\n[{label}] 균등 음성 후보 {total:,}개")
    for k in ("Compound", "Disease", GENE, "Side Effect", "Biological Process"):
        print(f"  {k:<20} {pct(c[k], total)}")


def main():
    kind, edges = load()
    kinds = collections.Counter(kind.values())
    print(f"노드 {len(kind):,}개 / 엣지 {len(edges):,}개 (역관계 미포함)")
    print("노드 유형:", dict(kinds.most_common()))

    deg = degree_by_node(edges)
    isolated_orig = [n for n in kind if deg[n] == 0]
    print(f"\n원본에서 이미 고립된 노드: {len(isolated_orig):,}개",
          dict(collections.Counter(kind[n] for n in isolated_orig)))

    ctd = [e for e in edges if e[1] == "CtD"]
    print(f"치료 관계(CtD): {len(ctd):,}개")

    # No Gene: 유전자와 연결된 엣지를 모두 제거
    nogene = [e for e in edges if kind[e[0]] != GENE and kind[e[2]] != GENE]
    print(f"\nNo Gene 엣지: {len(nogene):,}개 = 원본의 {100 * len(nogene) / len(edges):.1f}%")
    print("No Gene 남은 관계:", dict(collections.Counter(r for _, r, _ in nogene).most_common()))

    deg_ng = degree_by_node(nogene)
    non_gene = [n for n in kind if kind[n] != GENE]
    newly_isolated = [n for n in non_gene if deg_ng[n] == 0 and deg[n] > 0]
    print(f"\n유전자 제거로 새로 고립된 비유전자 노드: {len(newly_isolated):,}개")
    print(" 유형별:", dict(collections.Counter(kind[n] for n in newly_isolated).most_common()))
    for k in ("Compound", "Disease"):
        total_k = sum(1 for n in kind if kind[n] == k)
        iso_k = sum(1 for n in newly_isolated if kind[n] == k)
        print(f" {k} 고립 비율: {pct(iso_k, total_k)}  (원논문 Table S8: Compound 2.9%, Disease 1.4%)")

    # 균등 음성 후보 구성: 고립 노드 처리 정책에 따라 달라진다
    connected_orig = [n for n in kind if deg[n] > 0]
    pool_composition(connected_orig, kind, "Original, 연결된 노드만")
    pool_composition(non_gene, kind, "No Gene, 비유전자 노드 전부 유지")
    pool_composition([n for n in non_gene if deg_ng[n] > 0], kind, "No Gene, 고립 노드 제거")


if __name__ == "__main__":
    main()
