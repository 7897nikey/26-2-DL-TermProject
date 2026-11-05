import collections
import hashlib
import json
import random
import shutil
from check_structure import load, DATA
from pathlib import Path

kind, edges = load()

ctd = sorted(e for e in edges if e[1] == "CtD")
base = [e for e in edges if e[1] not in ("CtD", "CpD")]
n_cpd = sum(1 for e in edges if e[1] == "CpD")

print("CtD", len(ctd), "/ CpD(버림)", n_cpd, "/ rest", len(base))
assert len(ctd) == 755 and n_cpd == 390

SEED = 0
random.Random(SEED).shuffle(ctd)
folds = [ctd[i::5] for i in range(5)]

print("size of fold: ", [len(f) for f in folds])
assert all(len(f) == 151 for f in folds)
assert sorted(sum(folds, [])) == sorted(ctd)

def no_gene(es):
    return [e for e in es if kind[e[0]] != "Gene" and kind[e[2]] != "Gene"]

splits = []

for k in range(5):
    test = folds[k]
    valid = folds[(k+1)%5]
    train_ctd = [e for i, f in enumerate(folds) if i not in (k, (k+1)%5) for e in f]

    keep = base + train_ctd
    remove = no_gene(keep)

    pairs = {(s, t) for s, _, t in keep} | {(t, s) for s, _, t in keep}

    assert not any((s, t) in pairs for s, _, t in test+valid)
    assert all(kind[s] != "Gene" and kind[t] != "Gene" for s, _, t in remove)

    print(f"fold{k+1}: test {len(test)} / valid {len(valid)} / train CtD {len(train_ctd)}"
          f" / keep {len(keep):,} / remove {len(remove):,}")
    splits.append({"test":test, "valid":valid, "keep":keep, "remove":remove})

OUT = Path(__file__).resolve().parents[2] / "splits"

ents = sorted(kind)
e2i = {e : i for i, e in enumerate(ents)}
rels = sorted({r for _, r, _ in base+ctd})
r2i = {r : i for i, r in enumerate(rels)}

def write_triples(path, triples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for s, r, t in triples:
            f.write(f"{e2i[s]}\t{r2i[r]}\t{e2i[t]}\n")

shutil.rmtree(OUT, ignore_errors=True)  # 옛 파일이 manifest에 섞이지 않게 (언제든 다시 생성 가능)
OUT.mkdir()
with open(OUT / "entities.tsv", "w", encoding="utf-8", newline="\n") as f:
    for i, e in enumerate(ents):
        f.write(f"{i}\t{e}\t{kind[e]}\n")

with open(OUT / "relations.tsv", "w", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(rels):
        f.write(f"{i}\t{r}\n")

write_triples(OUT / "ctd_all.tsv", sorted(ctd))

for k, sp in enumerate(splits, start=1):
    d = OUT / f"fold{k}"
    write_triples(d / "test.tsv", sp["test"])
    write_triples(d / "valid.tsv", sp["valid"])
    write_triples(d / "keep" / "train.tsv", sp["keep"])
    write_triples(d / "remove" / "train.tsv", sp["remove"])

print(f"entity {len(ents):,} / relation {len(rels)} -> {OUT}")
assert len(ents) == 47031 and "CpD" not in r2i

def connected(es):
    # edge 1개 이상 노드 집합
    return {x for s, _, t in es for x in (s, t)}

def write_ids(path, nodes):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i in sorted(e2i[x] for x in nodes):
            f.write(f"{i}\n")

CD = ("Compound", "Disease")
full = {x for x in kind if kind[x] in CD}
orig_cd = {x for x in connected(base+ctd) if kind[x] in CD}
EXPECTED = {1: (1480, 134, 0, 2), 2: (1479, 134, 2, 1), 3: (1480, 134, 1, 1),
            4: (1481, 134, 1, 0), 5: (1482, 134, 0, 0)}

for k, sp in enumerate(splits, start=1):
    d = OUT / f"fold{k}"
    ck, cr = connected(sp["keep"]), connected(sp["remove"])
    common = {x for x in ck & cr if kind[x] in CD} # 두 graph에 모두 있는 약물과 질병

    # negative sample 후보 U
    write_ids(d / "keep" / "neg_pool_U.txt", ck)
    write_ids(d / "remove" / "neg_pool_U.txt", cr)

    tk = {x for x in ck if kind[x] not in CD} | common
    tr = {x for x in cr if kind[x] not in CD} | common
    write_ids(d / "keep" / "neg_pool_T.txt", tk)
    write_ids(d / "remove" / "neg_pool_T.txt", tr)

    out = {"test" : [], "valid" : []}
    with open(d / "excluded_queries.tsv", "w", encoding="utf-8", newline="\n") as f:
        for part in ("test", "valid"):
            for s, r, t in sp[part]:
                why = [n for n in (s, t) if n not in common]
                if why:
                    out[part].append((s, t))
                    f.write(f"{part}\t{e2i[s]}\t{e2i[t]}\t" + ",".join(why) + " not in common\n")

    n_c = sum(kind[x] == "Compound" for x in common)
    n_d = sum(kind[x] == "Disease" for x in common)
    print(f"fold{k}: U keep {len(ck):,} / U remove {len(cr):,} / common compound {n_c} disease {n_d}"
          f" / 제외 test {len(out['test'])} valid {len(out['valid'])}")

    assert (n_c, n_d, len(out["test"]), len(out['valid'])) == EXPECTED[k]
    assert not any(kind[x] == "Gene" for x in cr)
    assert cr <= ck  # A_prime uses keep positives and exactly B's negative pool.
    assert orig_cd <= ck
    
    write_ids(d / "candidates_common.txt", common)
    write_ids(d / "candidates_full.txt", full)
    sp.update(ck=ck, cr=cr, common=common, tk=tk, tr=tr, excluded=out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

rel_types = {r : (kind[s], kind[t]) for s, r, t in base+ctd}
assert all(rel_types[r] == (kind[s], kind[t]) for s, r, t in base+ctd)  # 관계마다 유형 쌍이 하나

fold_info = {}

for k, sp in enumerate(splits, start=1):
    d = OUT / f"fold{k}"

    # 관계별 통계: 양성 수, T 후보 수
    pos_k = collections.Counter(r for _, r, _ in sp["keep"])
    pos_r = collections.Counter(r for _, r, _ in sp["remove"])
    nt_k = collections.Counter(kind[x] for x in sp["tk"])
    nt_r = collections.Counter(kind[x] for x in sp["tr"])
    with open(d / "relation_stats.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("relation\thead_type\ttail_type\tkeep_pos\tremove_pos"
                "\tkeep_T_head\tkeep_T_tail\tremove_T_head\tremove_T_tail\n")
        for r in rels:
            h, t = rel_types[r]
            f.write(f"{r}\t{h}\t{t}\t{pos_k[r]}\t{pos_r[r]}"
                    f"\t{nt_k[h]}\t{nt_k[t]}\t{nt_r[h]}\t{nt_r[t]}\n")

    vd = collections.Counter(t for _, _, t in sp["valid"])
    vd_e1 = collections.Counter(t for s, _, t in sp["valid"] if s in sp["common"] and t in sp["common"])
    fold_info[f"fold{k}"] = {
        "test" : len(sp["test"]), "valid" : len(sp["valid"]),
        "keep_edges" : len(sp["keep"]), "remove_edges" : len(sp["remove"]),
        "U_keep" : len(sp["ck"]), "U_remove" : len(sp["cr"]),
        "common_compound" : sum(kind[x]=="Compound" for x in sp["common"]),
        "common_disease" : sum(kind[x]=="Disease" for x in sp["common"]),
        "excluded_test" : len(sp["excluded"]["test"]),
        "excluded_valid" : len(sp["excluded"]["valid"]),
        "valid_diseases" : len(vd),
        "valid_max_per_disease" : max(vd.values()),
        "valid_e1_per_disease" : dict(vd_e1),
    }


manifest = {
    "raw_sha256" : {p.name: sha256(p) for p in sorted(DATA.glob("hetionet-v1.0-*"))},
    "split_rule" : "sorted CtD tuples -> random.Random(0).shuffle -> fold i = [i::5], valid = next fold",
    "seed" : SEED,
    "removed_relations" : ["CpD"],
    "train_inverse" : True,
    "inverse_stored_in_files" : False,  # 역관계는 로더가 붙임
    "n_entities" : len(ents), "n_relations": len(rels),
    "folds" : fold_info,
    "conditions": {
        "A" : {"train" : "keep/train.tsv", "negative_pool": "keep/neg_pool_U.txt", "sampling": "uniform"},
        "A_prime" : {"train" : "keep/train.tsv", "negative_pool": "remove/neg_pool_U.txt", "sampling": "uniform", "models": ["distmult"]},
        "B" : {"train" : "remove/train.tsv", "negative_pool": "remove/neg_pool_U.txt", "sampling": "uniform"},
        "C" : {"train" : "keep/train.tsv", "negative_pool": "keep/neg_pool_T.txt", "sampling": "typed"},
        "D" : {"train" : "remove/train.tsv", "negative_pool": "remove/neg_pool_T.txt", "sampling": "typed"},
    },
    "files" : {p.relative_to(OUT).as_posix(): sha256(p)
              for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "manifest.json"},
}
with open(OUT / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
print("manifest 저장:", len(manifest["files"]), "개 파일 해시")
