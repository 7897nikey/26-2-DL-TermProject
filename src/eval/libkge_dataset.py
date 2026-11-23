"""splits/ → LibKGE 데이터셋 폴더 (조건·fold 하나).

사용: python src/eval/libkge_dataset.py --splits-dir splits --fold 1 --condition A --out data/libkge/fold1-A

규칙 (libkge_adapter.check_against_split·check_sampling을 통과하도록):
- train.del = 그 조건 학습 그래프(splits/fold{k}/{keep|remove}/train.tsv) 정방향 전부 + 역관계 트리플
  "<관계 이름>_inv" (X형, 계획서 5절, 기본). 설정에는 일반 모델(model: distmult 등)을 쓴다.
  --reciprocal이면 역관계를 넣지 않는다 (R형, 계획서 밖: CtD_inv의 약물 대체 음성이 3개뿐이라
  check_sampling이 막는다. 빠른 테스트용으로만, user.allow_nonplan_sampling: true와 함께).
- entity_ids = 그 학습 그래프에 연결된 노드만 (= neg_pool_U.txt). 순정 uniform은 데이터셋의 모든 개체에서
  오답을 뽑으므로, 고립 노드를 넣으면 조건 A/B의 오답 후보가 달라진다.
- valid.del·test.del = 그 fold의 CtD 중 두 개체가 모두 데이터셋에 있는 쌍. remove(B·D)에서는 유전자 제거로
  고립된 약물이 낀 쌍이 빠진다 (예: fold 1 valid 2쌍). LibKGE의 valid/test는 우리 평가에 쓰이지 않는다:
  학습 중 검증(libkge_job)과 시험 평가(evaluate_checkpoint)는 splits/ 파일을 직접 쓴다.
- dataset.yaml은 src/replication/make_dataset_yaml.py로 만든다.
- 외부 id는 이름(Compound::DB00945, CtD)이 기본. --id-format index면 우리 정수 번호.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter  # noqa: E402
import ranking  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
N_REL = 23


def build(splits_dir, fold, condition, out, id_format="name", with_inverse=True):
    """데이터셋 폴더를 만들고 {개수} 를 돌려준다. out이 이미 있으면 FileExistsError."""
    splits_dir, out = Path(splits_dir), Path(out)
    if out.exists():
        raise FileExistsError(f"이미 있다: {out}")
    if id_format not in ("name", "index"):
        raise ValueError(f"id_format은 name 또는 index: {id_format}")
    variant = adapter.graph_variant(splits_dir, condition)
    fd = splits_dir / f"fold{fold}"
    train = [tuple(map(int, r)) for r in ranking.read_tsv(fd / variant / "train.tsv")]
    ents = sorted({x for h, _r, t in train for x in (h, t)})
    if set(ents) != ranking.read_ids(fd / variant / "neg_pool_U.txt"):
        raise ValueError(f"{fd / variant}: 학습 그래프 연결 노드 != neg_pool_U.txt")
    ent_name = {int(i): n for i, n, _k in ranking.read_tsv(splits_dir / "entities.tsv")}
    rel_name = {int(i): n for i, n in ranking.read_tsv(splits_dir / "relations.tsv")}
    if len(rel_name) != N_REL:
        raise ValueError(f"relations.tsv 관계 수 {len(rel_name)} != {N_REL}")

    rels = list(range(N_REL)) + (list(range(N_REL, 2 * N_REL)) if with_inverse else [])

    def ext_r(r):
        b = rel_name[r % N_REL] if id_format == "name" else str(r % N_REL)
        return b if r < N_REL else b + "_inv"

    e2l = {e: i for i, e in enumerate(ents)}
    out.mkdir(parents=True)
    with open(out / "entity_ids.del", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{i}\t{ent_name[e] if id_format == 'name' else e}\n" for i, e in enumerate(ents))
    with open(out / "relation_ids.del", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{r}\t{ext_r(r)}\n" for r in rels)

    def write(name, trs):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{e2l[h]}\t{r}\t{e2l[t]}\n" for h, r, t in trs)

    if with_inverse:
        train = train + [(t, r + N_REL, h) for h, r, t in train]
    write("train.del", train)
    counts = {"entities": len(ents), "train": len(train)}
    for part in ("valid", "test"):
        rows = [tuple(map(int, r)) for r in ranking.read_tsv(fd / f"{part}.tsv")]
        kept = [t for t in rows if t[0] in e2l and t[2] in e2l]
        write(f"{part}.del", kept)
        counts[part] = len(kept)
        counts[f"{part}_dropped"] = len(rows) - len(kept)
    subprocess.run([sys.executable, str(REPO / "src" / "replication" / "make_dataset_yaml.py"), str(out)],
                   check=True, capture_output=True)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description="splits → LibKGE 데이터셋 폴더")
    ap.add_argument("--splits-dir", default=str(REPO / "splits"))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--condition", required=True, choices=adapter.CONDITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-format", default="name", choices=("name", "index"))
    ap.add_argument("--reciprocal", action="store_true",
                    help="역관계를 넣지 않는다 (R형, 계획서 밖. 기본은 역관계를 <이름>_inv 관계로 넣는 X형)")
    args = ap.parse_args(argv)
    counts = build(args.splits_dir, args.fold, args.condition, args.out, args.id_format, not args.reciprocal)
    print(f"{args.out}: {counts}")


if __name__ == "__main__":
    main()
