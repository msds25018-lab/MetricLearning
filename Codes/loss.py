# loss.py
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import pairwise_distance


class ContrastiveLoss(nn.Module):
    
    def __init__(self, margin: float = 1.0, reduction: str = "mean"):
        
        super().__init__()
        
        self.margin = float(margin)
        self.reduction = reduction

    def forward(self, emb1, emb2, target):
        target = target.float()
        
        dist = F.pairwise_distance(emb1, emb2, p=2)
        
        loss = target * dist + (1.0 - target) * F.relu(self.margin - dist).pow(2)

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        
        return loss.mean() #forward end/ inside forward function


class TripletLoss(nn.Module):
    
    def __init__(self, margin: float = 0.2, reduction: str = "mean"):
        
        super().__init__()
        self.margin = float(margin)
        
        
        self.reduction = reduction

    def forward(self, anchor, positive, negative):
        
        d_pos = F.pairwise_distance(anchor, positive, p=2)
        d_neg = F.pairwise_distance(anchor, negative, p=2)
        loss = F.relu(d_pos - d_neg + self.margin)

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        
        
        return loss.mean() #forwards function end


def batch_hard_mining( # batch_hard_mining loss
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    return_indices: bool = False,
):
    
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [N, D]")

    labels = labels.view(-1)
    n = embeddings.size(0)
    if n <= 1:
        raise ValueError("batch_hard_mining needs at least 2 embeddings")

    dist_matrix = pairwise_distance(embeddings, squared=False)

    same = labels.unsqueeze(1).eq(labels.unsqueeze(0))
    eye = torch.eye(n, dtype=torch.bool, device=embeddings.device)
    pos_mask = same & ~eye
    neg_mask = ~same

    # hardest positive =  farthest same class sample
    pos_dist = dist_matrix.masked_fill(~pos_mask, float("-inf"))
    hardest_pos_dist, pos_idx = pos_dist.max(dim=1)

    # hardest negative =  nearest different class sample
    neg_dist = dist_matrix.masked_fill(~neg_mask, float("inf"))
    hardest_neg_dist, neg_idx = neg_dist.min(dim=1)

    valid = torch.isfinite(hardest_pos_dist) & torch.isfinite(hardest_neg_dist)
    if not torch.any(valid):
        raise ValueError("Batch-hard mining requires at least one valid positive and negative per anchor") # torch checks to see .dll errors

    loss = F.relu(hardest_pos_dist[valid] - hardest_neg_dist[valid] + margin)
    loss = loss.mean()

    if return_indices:
        return loss, pos_idx, neg_idx
    return loss
