"""LibKGE 데이터 폴더에 dataset.yaml이 없을 때 만들어 준다.

사용: python src/replication/make_dataset_yaml.py <데이터 폴더>
폴더에 entity_ids.del, relation_ids.del, train.del, valid.del, test.del이 있어야 한다.
"""
import sys
from pathlib import Path


def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    folder = Path(sys.argv[1])
    out = folder / "dataset.yaml"
    if out.exists():
        print(f"{out} 이미 있음")
        return
    lines = [
        "dataset:",
        f"  name: {folder.name}",
        f"  num_entities: {count_lines(folder / 'entity_ids.del')}",
        f"  num_relations: {count_lines(folder / 'relation_ids.del')}",
        "  files:",
    ]
    for key in ("entity_ids", "entity_strings", "relation_ids", "relation_strings"):
        fname = "entity_ids.del" if key.startswith("entity") else "relation_ids.del"
        lines += [f"    {key}:", f"      filename: {fname}", "      type: map"]
    for split in ("train", "valid", "test"):
        lines += [
            f"    {split}:",
            f"      filename: {split}.del",
            "      type: triples",
            f"      split_type: {split}",
            f"      size: {count_lines(folder / f'{split}.del')}",
        ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out} 작성")


if __name__ == "__main__":
    main()
