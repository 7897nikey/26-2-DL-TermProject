import random
import torch

def filter_pool_by_type(pool, entity_to_type, target_type):
    filtered_pool = [int(entity_id) for entity_id in pool if entity_to_type[int(entity_id)] == target_type]
    filtered_pool = torch.tensor(filtered_pool, dtype=torch.long)
    return filtered_pool

def build_type_pools(neg_pool, entity_to_type):
    filtered_pools = {}

    for entity_id in neg_pool:
        entity_type = entity_to_type[int(entity_id)]

        if entity_type not in filtered_pools:
            filtered_pools[entity_type] = []
            
        filtered_pools[entity_type].append(int(entity_id))

    return filtered_pools



def sample_negative_type_constrained(positive, type_pools, entity_to_type, known_positives):
    head, relation, tail = map(int, positive)
    head_type = entity_to_type[head]
    tail_type = entity_to_type[tail]

    head_change = random.choice([True, False])


    if head_change:
        max_attempts = 100

        for _ in range(max_attempts):
            candidate = int(random.choice(type_pools[head_type]))

            if (candidate, relation, tail) not in known_positives:
                return (candidate, relation, tail)

        raise ValueError("Failed to sample a valid negative.")
            
    else:            
        max_attempts = 100

        for _ in range(max_attempts):
            candidate = int(random.choice(type_pools[tail_type]))

            if (head, relation, candidate) not in known_positives:
                return (head, relation, candidate)

        raise ValueError("Failed to sample a valid negative.")        

def sample_negative_unconstrained(positive, neg_pool_U, known_positives):
    head,relation,tail = map(int, positive)
    head_change = random.choice([True, False])

    if head_change:
        max_attempts = 100

        for _ in range(max_attempts):
            candidate = int(random.choice(neg_pool_U))

            if (candidate, relation, tail) not in known_positives:
                return (candidate, relation, tail)

        raise ValueError("Failed to sample a valid negative.")
    else:
        max_attempts = 100

        for _ in range(max_attempts):
            candidate = int(random.choice(neg_pool_U))

            if (head, relation, candidate) not in known_positives:
                return (head, relation, candidate)

        raise ValueError("Failed to sample a valid negative.")

def sample_negative(positive,sampling_type,neg_pool,entity_to_type,known_positives):
    if sampling_type == "U":
        return sample_negative_unconstrained(positive, neg_pool, known_positives)

    elif sampling_type == "T":
        return sample_negative_type_constrained(positive, neg_pool, entity_to_type, known_positives)

    else:
        raise ValueError(f"Invalid sampling_type: {sampling_type}. Must be 'U' or 'T'.")

def sample_negative_batch(positive_batch, sampling_type, neg_pool, entity_to_type, known_positives, k):
    #k는 positive tuple하나당 negative sample의 수
    negative_tuples = []

    for positive in positive_batch:
        for _ in range(k):
            negative_tuple = sample_negative(
                positive,
                sampling_type,
                neg_pool,
                entity_to_type,
                known_positives
            )
            negative_tuples.append(negative_tuple)

    negative_tuples = torch.tensor(negative_tuples, dtype=torch.long)
    return negative_tuples
