from torch import nn

from recsys.features import FIELDS

from .fm import FM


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
