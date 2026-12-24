"""User tower with shared movie embeddings and sampled softmax."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from recsys.features import USER_FIELDS


class YouTubeDNN(nn.Module):
    def __init__(self, sizes, dim):
        super().__init__()
        self.embeddings = nn.ModuleDict(
            {
                k: nn.Embedding(sizes[k], dim, padding_idx=0)
                for k in (*USER_FIELDS, "movie_id", "genres")
            }
        )
        self.user = nn.Sequential(
            nn.Linear((len(USER_FIELDS) + 2) * dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )

    def forward(self, batch):
        parts = [self.embeddings[k](batch[k]) for k in USER_FIELDS]
        for name in ("movie_id", "genres"):
            ids = batch["hist_" + name]
            count = ids.ne(0).sum(1, keepdim=True).clamp_min(1)
            parts.append(self.embeddings[name](ids).sum(1) / count)
        return F.normalize(self.user(torch.cat(parts, dim=1)), dim=-1)

    def items(self, ids):
        return F.normalize(self.embeddings["movie_id"](ids), dim=-1)

    def loss(self, batch, catalog, negatives=20):
        # Sample only movies available at the training cutoff, skipping the target.
        target = batch["movie_id"][:, None]
        n = len(catalog)
        positions = torch.searchsorted(catalog, target.contiguous())
        sampled = torch.randint(n - 1, (len(target), negatives), device=target.device)
        sampled = catalog[sampled + sampled.ge(positions)]
        ids = torch.cat((target, sampled), dim=1)
        scores = (self(batch)[:, None] * self.items(ids)).sum(-1) / 0.1
        # Correct the sampled contribution to the softmax denominator.
        scores[:, 1:] += math.log((n - 1) / negatives)
        return F.cross_entropy(scores, torch.zeros_like(target[:, 0]))
