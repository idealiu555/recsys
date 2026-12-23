import torch
from torch import nn

from recsys.features import FIELDS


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
