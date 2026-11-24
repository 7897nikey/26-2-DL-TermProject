import torch

def build_type_pools(neg_pool, entity_to_type):
    filtered_pools = {}

    for entity_id in neg_pool:
        entity_type = entity_to_type[int(entity_id)]

        if entity_type not in filtered_pools:
            filtered_pools[entity_type] = []
            
        filtered_pools[entity_type].append(int(entity_id))

    # 리스트 → 텐서 (sample_negative_from_pool에서 텐서 인덱싱으로 뽑기 위해)
    for entity_type in filtered_pools:
        filtered_pools[entity_type] = torch.tensor(filtered_pools[entity_type], dtype=torch.long)

    return filtered_pools

def sample_negative_from_pool(positive, head_pool, tail_pool, n_head=3, n_tail=110):
    # positive: (B, 3) 정답 배치. U면 head_pool, tail_pool에 같은 풀을 넣는다
    B = positive.size(0)
    device = positive.device
    head_pool = head_pool.to(device)
    tail_pool = tail_pool.to(device)

    h, r, t = positive[:, 0], positive[:, 1], positive[:, 2]    # 각각 (B,)

    head_idx = torch.randint(0, len(head_pool), (B, n_head), device=device)
    head = head_pool[head_idx]                                  # (B, n_head)

    tail_idx = torch.randint(0, len(tail_pool), (B, n_tail), device=device)
    tail = tail_pool[tail_idx]                                  # (B, n_tail)

    # 바꾸지 않는 칸은 정답 값을 옆으로 복사: (B,) -> (B, 1) -> (B, n)
    head_neg = torch.stack([head, r.unsqueeze(1).expand(B, n_head), t.unsqueeze(1).expand(B, n_head)], dim=2)
    tail_neg = torch.stack([h.unsqueeze(1).expand(B, n_tail), r.unsqueeze(1).expand(B, n_tail), tail], dim=2)

    return head_neg, tail_neg                                   # (B, n_head, 3), (B, n_tail, 3)


def sample_negative_batch(positive_batch, sampling_type, neg_pool, entity_to_type, n_head=3, n_tail=110):
    # 학습 중 필터링은 하지 않는다 (원논문 설정). 오답 개수는 head 3 / tail 110
    # 반환: head_neg (B, n_head, 3), tail_neg (B, n_tail, 3)

    if sampling_type == "U":
        # neg_pool: 텐서 하나. 앞뒤 모두 같은 상자
        return sample_negative_from_pool(positive_batch, neg_pool, neg_pool, n_head, n_tail)

    elif sampling_type == "T":
        # neg_pool: build_type_pools 결과 {유형: 텐서}
        # Hetionet은 관계마다 head/tail 유형이 하나로 정해져 있다 (예: CtD = Compound → Disease)
        # → 배치를 관계별로 나눠, 그 관계의 유형 상자로 뽑는다. 반복은 관계 수만큼만
        B = positive_batch.size(0)
        device = positive_batch.device
        head_neg = torch.empty((B, n_head, 3), dtype=torch.long, device=device)
        tail_neg = torch.empty((B, n_tail, 3), dtype=torch.long, device=device)

        for relation in positive_batch[:, 1].unique():
            rows = positive_batch[:, 1] == relation             # 이 관계인 줄 (True/False)
            first = positive_batch[rows][0]                     # 그 관계의 아무 정답 하나
            head_type = entity_to_type[int(first[0])]
            tail_type = entity_to_type[int(first[2])]

            h_neg, t_neg = sample_negative_from_pool(
                positive_batch[rows], neg_pool[head_type], neg_pool[tail_type], n_head, n_tail
            )
            head_neg[rows] = h_neg                              # 원래 줄 위치에 채워 넣기
            tail_neg[rows] = t_neg

        return head_neg, tail_neg

    else:
        raise ValueError(f"Invalid sampling_type: {sampling_type}. Must be 'U' or 'T'.")
