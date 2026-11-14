import torch
import torch.nn as nn

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    negative_sampler,
    device,
    sampling_type,
    neg_pool,
    entity_to_type,
    known_positives,
    k
):
    model.train()

    total_loss = 0.0

    criterion = torch.nn.BCEWithLogitsLoss()

    for (positive_batch,) in train_loader:
        negative_batch = negative_sampler(
            positive_batch, 
            sampling_type, 
            neg_pool, 
            entity_to_type, 
            known_positives, 
            k
        )

        positive_batch = positive_batch.to(device)
        negative_batch = negative_batch.to(device)

        positive_scores = model(positive_batch).reshape(-1)
        negative_scores = model(negative_batch).reshape(-1)
        scores = torch.cat([positive_scores, negative_scores], dim=0)

        positive_labels = torch.ones_like(positive_scores)
        negative_labels = torch.zeros_like(negative_scores)
        labels = torch.cat([positive_labels, negative_labels])

        loss = criterion(scores, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


