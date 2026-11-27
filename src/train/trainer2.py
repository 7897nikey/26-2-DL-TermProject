import torch
import torch.nn.functional as F

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    negative_sampler,
    device,
    sampling_type,
    neg_pool,
    entity_to_type
):
    model.train()

    total_loss = 0.0

    for (positive_batch,) in train_loader:
        positive_batch = positive_batch.to(device)

        # 오답이 두 묶음으로 나온다: 앞을 바꾼 것 (B, 3, 3), 뒤를 바꾼 것 (B, 110, 3)
        head_neg, tail_neg = negative_sampler(
            positive_batch,
            sampling_type,
            neg_pool,
            entity_to_type
        )

        # R-GCN encoder: batch당 한 번 인코딩. 정답/오답 점수 계산에 같은 z를 공유 (동일한 entity embedding 사용)
        z = model.encode()

        B = positive_batch.size(0)
        positive_scores = model(positive_batch, z).reshape(-1)                      # (B,)
        head_neg_scores = model(head_neg.reshape(-1, 3), z).reshape(B, -1)          # (B, 3)
        tail_neg_scores = model(tail_neg.reshape(-1, 3), z).reshape(B, -1)          # (B, 110)

        labels = torch.zeros(B, dtype=torch.long, device=device)                    # 정답은 항상 0번 칸
        head_scores = torch.cat([positive_scores.unsqueeze(1), head_neg_scores], dim=1)   # (B, 1 + 3)
        tail_scores = torch.cat([positive_scores.unsqueeze(1), tail_neg_scores], dim=1)   # (B, 1 + 110)

        loss = F.cross_entropy(head_scores, labels) + F.cross_entropy(tail_scores, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)