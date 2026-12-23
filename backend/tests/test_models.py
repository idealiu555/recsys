from itertools import combinations

import torch

from recsys.features import FIELDS
from recsys.models.ranking.fm import FM


def test_fm_equals_explicit_pairwise_sum():

    model = FM(dict.fromkeys(FIELDS, 4), dim=3)
    batch = {field: torch.tensor([0, 1, 2]) for field in FIELDS}
    factors = [layer(batch[k]) for layer, k in zip(model.factors, FIELDS)]
    linear = sum(layer(batch[k]).squeeze(-1) for layer, k in zip(model.linear, FIELDS))
    expected = linear + sum((a * b).sum(-1) for a, b in combinations(factors, 2))
    torch.testing.assert_close(model(batch), expected)
    assert model(batch)[0].item() == 0
