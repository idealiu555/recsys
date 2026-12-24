"""TokenFormer (arXiv:2604.13737), using the action-free, single-target stream."""

import torch
from torch import nn
from torch.nn import functional as F

from recsys.features import USER_FIELDS

from .tokenizer import MovieTokenizer


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


class InteractionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width)
        self.qkvg = nn.Linear(width, 4 * width, bias=False)
        self.ffn_norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(2 * width, width, bias=False)

    def forward(self, x, mask, cos, sin):
        q, k, v, gate = self.qkvg(self.norm(x)).chunk(4, -1)
        # The mask selects a suffix of queries while keys cover the full input.
        start = x.size(1) - mask.size(-2)
        x, q, gate = x[:, start:], q[:, start:], gate[:, start:]
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(
            rotate(q, cos[start:], sin[start:]), rotate(k, cos, sin), v, attn_mask=mask
        )
        x = x + gate.sigmoid() * out.transpose(1, 2).flatten(2)
        a, b = self.up(self.ffn_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class TokenFormer(nn.Module):
    def __init__(self, sizes, dim, items):
        super().__init__()
        width, heads = 64, 4
        self.tokens = MovieTokenizer(sizes, dim, items, width)
        self.sep = nn.Parameter(torch.randn(2, width) * 0.02)
        head_dim = width // heads
        freq = 10000 ** (-torch.arange(0, head_dim, 2) / head_dim)
        self.register_buffer("freq", freq, persistent=False)
        self.full = nn.ModuleList(InteractionBlock(width, heads) for _ in range(2))
        self.local = nn.ModuleList(InteractionBlock(width, heads) for _ in range(2))
        self.head = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, 1))

    def forward(self, batch):
        users, history, target, valid = self.tokens(batch)
        sep1, sep2 = self.sep[:, None, None, :].expand(-1, users.size(0), 1, -1)
        x = torch.cat((users, sep1, history, sep2, target), 1)
        prefix = len(USER_FIELDS)
        valid = F.pad(valid, (prefix + 1, 2), value=True)
        pos = torch.arange(x.size(1), device=x.device)
        # Static fields share position zero. Separators share their adjacent field positions.
        angles = (pos - prefix).clamp(0, history.size(1) + 1)[:, None] * self.freq
        cos, sin = angles.cos(), angles.sin()
        distance = pos[:, None] - pos
        mask = (distance >= 0) & valid[:, None, None, :]
        for block in self.full:
            x = block(x, mask, cos, sin)

        # Only the last 16 outputs of the 32-wide layer can reach the final target.
        # Discard the static prefix (Eq. 15) and crop each receptive field from the right.
        wide, narrow = 32, 16
        left = max(prefix, x.size(1) - (wide + narrow - 1))
        query = max(prefix, x.size(1) - narrow)
        local = mask[:, :, query:, left:] & (distance[query:, left:] < wide)
        x = self.local[0](x[:, left:], local, cos[left:], sin[left:])
        x = self.local[1](x, mask[:, :, -1:, query:], cos[query:], sin[query:])
        return self.head(x[:, 0]).squeeze(-1)
