"""All rankers take a batch of encoded fields and return one logit per candidate."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import FIELDS, USER_FIELDS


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

    def loss(self, batch, negatives=20):
        # Uniformly sample with replacement from all real IDs except the target.
        target = batch["movie_id"][:, None]
        n = self.embeddings["movie_id"].num_embeddings - 1
        sampled = torch.randint(1, n, (len(target), negatives), device=target.device)
        sampled += sampled.ge(target)
        ids = torch.cat((target, sampled), dim=1)
        scores = (self(batch)[:, None] * self.items(ids)).sum(-1) / 0.1
        # Correct the sampled contribution to the softmax denominator.
        scores[:, 1:] += math.log((n - 1) / negatives)
        return F.cross_entropy(scores, torch.zeros_like(target[:, 0]))


class FM(nn.Module):
    def __init__(self, sizes, dim):
        super().__init__()
        self.linear = nn.ModuleList(nn.Embedding(sizes[k], 1, padding_idx=0) for k in FIELDS)
        self.factors = nn.ModuleList(nn.Embedding(sizes[k], dim, padding_idx=0) for k in FIELDS)
        self.bias = nn.Parameter(torch.zeros(()))
        for layer in (*self.linear, *self.factors):
            nn.init.normal_(layer.weight[1:], std=0.02)

    def interactions(self, batch):
        linear = sum(layer(batch[k]) for k, layer in zip(FIELDS, self.linear))
        x = torch.stack([layer(batch[k]) for k, layer in zip(FIELDS, self.factors)], dim=1)
        pairs = (x.sum(1).square() - x.square().sum(1)).sum(1) * 0.5
        return linear.squeeze(-1) + pairs + self.bias, x

    def forward(self, batch):
        return self.interactions(batch)[0]


class DeepFM(FM):
    def __init__(self, sizes, dim):
        super().__init__(sizes, dim)
        self.deep = nn.Sequential(
            nn.Linear(len(FIELDS) * dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, batch):
        fm, x = self.interactions(batch)
        return fm + self.deep(x.flatten(1)).squeeze(-1)


RANKERS = {"deepfm": DeepFM, "fm": FM}
