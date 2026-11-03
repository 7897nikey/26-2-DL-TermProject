"""원논문(Ratajczak et al., 2022) LibKGE 데이터셋 점검.

사용 (저장소 루트에서): python src/dataprep/check_paper_data.py <데이터셋 폴더> [<데이터셋 폴더> ...]
예:   python src/dataprep/check_paper_data.py data/paper/hetionet-fold1-*-with-inverse

각 폴더의 entity_ids.del / relation_ids.del / train·valid·test.del 을 읽어
개체·관계 수, 유형 구성, 치료 관계(CtD) 분할, 시험 관계 누출 여부를 센다.
"""
import collections
import sys
from pathlib import Path

from check_structure import DATA, load_kinds


def read_ids(path):
    ids = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            idx, name = line.rstrip("\n").split("\t", 1)
            ids[int(idx)] = name
    return ids


def read_triples(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [tuple(map(int, line.split("\t")[:3])) for line in f if line.strip()]


def kind_of(name):
    return name.split("::", 1)[0] if "::" in name else "?"


def official_compounds_diseases():
    out = {"Compound": set(), "Disease": set()}
    if (DATA / "hetionet-v1.0-nodes.tsv").exists():  # 원본이 없으면 이 비교만 건너뜀
        for node_id, k in load_kinds().items():
            if k in out:
                out[k].add(node_id)
    return out


def check(folder, official):
    folder = Path(folder)
    ents = read_ids(folder / "entity_ids.del")
    rels = read_ids(folder / "relation_ids.del")
    splits = {s: read_triples(folder / f"{s}.del") for s in ("train", "valid", "test")}

    print(f"\n===== {folder.name} =====")
    print(f"개체 {len(ents):,} / 관계 {len(rels)}")
    print("관계 이름:", sorted(rels.values()))
    kinds = collections.Counter(kind_of(n) for n in ents.values())
    print("개체 유형:", dict(kinds.most_common()))
    total = len(ents)
    for k in ("Compound", "Disease", "Gene"):
        print(f"  균등 음성 후보 중 {k}: {kinds[k]:,} ({100 * kinds[k] / total:.1f}%)")

    ctd_ids = {i for i, n in rels.items() if n.split("_")[0] == "CtD"}  # CtD와 CtD_inv
    for s, tr in splits.items():
        n_ctd = sum(1 for _, p, _ in tr if p in ctd_ids)
        print(f"  {s}: 트리플 {len(tr):,} / 그중 CtD {n_ctd:,}")

    # 시험·검증 트리플이 학습에 그대로(또는 뒤집혀) 있는지
    train = set(splits["train"])
    train_pairs = {(s, o) for s, _, o in splits["train"]} | {(o, s) for s, _, o in splits["train"]}
    for s in ("valid", "test"):
        exact = sum(1 for t in splits[s] if t in train)
        pair = sum(1 for h, _, t in splits[s] if (h, t) in train_pairs)
        print(f"  {s} 중 학습에 똑같은 트리플: {exact} / 같은 개체 쌍(관계 무관, 방향 무관): {pair}")

    # 공식 Hetionet 대비 빠진 약물·질병 (= 고립되어 제외된 것으로 추정)
    names = set(ents.values())
    for k, ids in official.items():
        if ids:
            missing = len(ids - names)
            print(f"  공식 {k} {len(ids):,}개 중 데이터셋에 없는 것: {missing} ({100 * missing / len(ids):.1f}%)")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    official = official_compounds_diseases()
    for folder in sys.argv[1:]:
        check(folder, official)


if __name__ == "__main__":
    main()
