import csv
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_entities(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')

        entity_to_id = {}
        entity_to_type = {}
        entity_to_name = {}

        for row in reader:
            entity_id = int(row[0])
            entity_name = row[1]
            entity_type = row[2]
            entity_to_id[entity_name] = entity_id
            entity_to_type[entity_id] = entity_type
            entity_to_name[entity_id] = entity_name
        
    return entity_to_id,entity_to_type, entity_to_name

def load_relations(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')

        relation_to_id = {}
        id_to_relation = {}

        for row in reader:
            relation_id = int(row[0])
            relation_name = row[1]
            relation_to_id[relation_name] = relation_id
            id_to_relation[relation_id] = relation_name

    return relation_to_id, id_to_relation

def load_triples(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')

        triples = []

        for row in reader:
            head_id = int(row[0])
            relation_id = int(row[1])
            tail_id = int(row[2])
            triples.append((head_id, relation_id, tail_id))
    
    triples = torch.tensor(triples, dtype=torch.long)

    return triples

def load_negative_pool(path):
    with open(path, 'r', encoding='utf-8') as f:
        negative_pool = []

        for line in f:
            negative_pool.append(int(line.strip()))

    negative_pool = torch.tensor(negative_pool, dtype=torch.long)

    return negative_pool

def add_inverse_relations(triples, num_relations):
    original_triples = triples.clone()
    inverse_triples = original_triples.clone()

    inverse_triples[:, 0] = original_triples[:, 2]
    inverse_triples[:, 2] = original_triples[:, 0]
    inverse_triples[:, 1] = original_triples[:, 1] + num_relations

    relations = torch.cat([original_triples, inverse_triples], dim=0)

    return relations

def load_dataset(data_dir, fold, variant):
    if variant not in ['keep', 'remove']:
        raise ValueError(f"Invalid variant: {variant}. Must be 'keep' or 'remove'.")
    if fold not in [1, 2, 3, 4, 5]:
        raise ValueError(f"Invalid fold: {fold}. Must be an integer between 1 and 5.")

    data_dir = Path(data_dir)
    fold_dir = f'fold{fold}'

    entities_path = data_dir / 'entities.tsv'
    relations_path = data_dir / 'relations.tsv'

    valid_path = data_dir / fold_dir / 'valid.tsv'
    test_path = data_dir / fold_dir / 'test.tsv'

    train_path = data_dir / fold_dir / variant / 'train.tsv'
    neg_pool_U_path = data_dir / fold_dir / variant / 'neg_pool_U.txt'
    neg_pool_T_path = data_dir / fold_dir / variant / 'neg_pool_T.txt'

    entity_to_id, entity_to_type, entity_to_name = load_entities(entities_path)

    relation_to_id, id_to_relation = load_relations(relations_path)

    train_triples = load_triples(train_path)
    valid_triples = load_triples(valid_path)
    test_triples = load_triples(test_path)

    neg_pool_U = load_negative_pool(neg_pool_U_path)
    neg_pool_T = load_negative_pool(neg_pool_T_path)

    num_original_relations = len(relation_to_id)
    train_with_inverse = add_inverse_relations(train_triples, num_original_relations)

    dataset = {
        "entity_to_id": entity_to_id,
        "entity_to_type": entity_to_type,
        "entity_to_name": entity_to_name,
        "relation_to_id": relation_to_id,
        "id_to_relation": id_to_relation,
        "train_triples": train_triples,
        "train_with_inverse": train_with_inverse,
        "valid_triples": valid_triples,
        "test_triples": test_triples,
        "neg_pool_U": neg_pool_U,
        "neg_pool_T": neg_pool_T,
        "num_entities": len(entity_to_id),
        "num_original_relations": num_original_relations,
        "num_relations": len(relation_to_id) * 2,
    }

    return dataset


def create_train_loader(triples, batch_size):
    dataset = TensorDataset(triples)

    train_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True
    )

    return train_loader


"""
def inspect_relation_types(train_triples, entity_to_type):
    relation_types = {}

    for head, relation, tail in train_triples.tolist():
        head_type = entity_to_type[head]
        tail_type = entity_to_type[tail]

        relation_types.setdefault(relation, set()).add((head_type, tail_type))

    return relation_types
"""
