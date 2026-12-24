"""OneTrans (arXiv:2510.26104), with grouped user and target NS tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from recsys.features import USER_FIELDS

from .tokenizer import MovieTokenizer

NS_COUNT = len(USER_FIELDS) + 1


class FieldLinear(nn.Module):
    """One matrix per non-sequential token."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.specific = nn.Parameter(torch.empty(NS_COUNT, inputs, outputs))
        bound = inputs**-0.5
        nn.init.uniform_(self.specific, -bound, bound)

    def forward(self, x):
        return torch.einsum("bni,nio->bno", x, self.specific)


class MixedLinear(FieldLinear):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs)
        self.shared = nn.Linear(inputs, outputs, bias=False)

    def forward(self, x):
        events = self.shared(x[:, :-NS_COUNT])
        fields = super().forward(x[:, -NS_COUNT:])
        return torch.cat((events, fields), 1)


class OneTransBlock(nn.Module):
    def __init__(self, width, heads, *, final):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width)
        # Only field outputs reach the prediction head. Keep all event keys and values.
        self.final = final
        projection = FieldLinear if final else MixedLinear
        self.query = projection(width, width)
        self.kv = MixedLinear(width, 2 * width)
        self.ffn = nn.Sequential(
            nn.RMSNorm(width),
            projection(width, 4 * width),
            nn.SiLU(),
            projection(4 * width, width),
        )

    def forward(self, x, valid):
        # Only recent events issue queries. Keys and values still cover the full input.
        events = x.size(1) - NS_COUNT
        drop = events if self.final else events // 2
        z = self.norm(x)
        q = self.query(z[:, drop:])
        k, v = self.kv(z).chunk(2, -1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        # A rectangular causal mask must align the *last* query with the last key.
        pos = torch.arange(x.size(1), device=x.device)
        causal = pos[drop:, None] >= pos
        mask = causal & valid[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x[:, drop:] + out.transpose(1, 2).flatten(2)
        return x + self.ffn(x), valid[:, drop:]


class OneTrans(nn.Module):
    def __init__(self, sizes, dim, items):
        super().__init__()
        width, heads = 64, 4
        self.tokens = MovieTokenizer(sizes, dim, items, width)
        self.blocks = nn.ModuleList(OneTransBlock(width, heads, final=i == 2) for i in range(3))
        self.head = nn.Sequential(nn.RMSNorm(width), nn.Flatten(), nn.Linear(NS_COUNT * width, 1))

    def forward(self, batch):
        users, history, target, valid = self.tokens(batch)
        x = torch.cat((history, users, target), 1)
        valid = F.pad(valid, (0, NS_COUNT), value=True)
        for block in self.blocks:
            x, valid = block(x, valid)
        return self.head(x).squeeze(-1)
