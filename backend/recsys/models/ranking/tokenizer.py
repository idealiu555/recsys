"""Field and movie tokens shared by the two sequential rankers."""

import torch
from torch import nn

from recsys.features import FIELDS, ITEM_FIELDS, USER_FIELDS


class MovieTokenizer(nn.Module):
    def __init__(self, sizes, dim, items, width):
        super().__init__()
        # The checkpoint schema already owns this catalog.
        self.register_buffer("catalog", torch.tensor(items), persistent=False)
        self.embedding = nn.ModuleDict(
            {k: nn.Embedding(sizes[k], dim, padding_idx=0) for k in FIELDS}
        )
        self.users = nn.ModuleDict({k: nn.Linear(dim, width) for k in USER_FIELDS})
        self.history = nn.Linear(len(ITEM_FIELDS) * dim, width)
        self.target = nn.Linear(len(ITEM_FIELDS) * dim, width)

    def forward(self, batch):
        users = torch.stack(
            [layer(self.embedding[k](batch[k])) for k, layer in self.users.items()], 1
        )
        ids = batch["hist_movie_id"]
        # Use the same movie fields as the target, not the flattened retrieval genre stream.
        columns = self.catalog[ids].unbind(-1)
        history = torch.cat([self.embedding[k](v) for k, v in zip(ITEM_FIELDS, columns)], -1)
        target = torch.cat([self.embedding[k](batch[k]) for k in ITEM_FIELDS], -1)
        return users, self.history(history), self.target(target).unsqueeze(1), ids.ne(0)
