import pytest
import torch
from torch.nn import functional as F

from recsys.artifacts import load, save
from recsys.features import USER_FIELDS, online_batch
from recsys.models.registry import build_model


@pytest.mark.parametrize("name", ["onetrans", "tokenformer"])
def test_sequence_scores_and_checkpoint(name, samples, tmp_path):
    torch.manual_seed(42)
    schema = samples["schema"]
    model = build_model(name, schema, dim=8)
    batch = online_batch(schema, {}, [{"movie_id": 24}] * 3)
    batch["hist_movie_id"] = torch.tensor([[0, 0, 0], [0, 1, 2], [0, 2, 1]])
    scores = model(batch)
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()
    assert not torch.isclose(scores[1], scores[2])
    scores.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    # Movie 1 only occurs in history, so the prediction must depend on that event.
    assert model.tokens.embedding["movie_id"].weight.grad[1].abs().sum() > 0

    path = tmp_path / f"{name}.pt"
    save(path, name, model, schema, 8, {})
    predictor = load(path, name)
    user = {"hist_movie_ids": [90, 12]}
    single = online_batch(predictor.schema, user, [{"movie_id": 24}])
    torch.testing.assert_close(predictor.model(single), scores[1:2])


@pytest.fixture
def attention_masks(monkeypatch):
    masks = []
    attention = F.scaled_dot_product_attention

    def record(q, k, v, *, attn_mask):
        masks.append(attn_mask[0, 0])
        return attention(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    return masks


def test_onetrans_pyramid_uses_full_keys_and_offset_queries(samples, attention_masks):
    schema = samples["schema"]
    model = build_model("onetrans", schema, 16)
    batch = online_batch(schema, {}, [{"movie_id": 24}])
    batch["hist_movie_id"] = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    model(batch)
    ns = len(USER_FIELDS) + 1
    assert [m.shape for m in attention_masks] == [
        (4 + ns, 8 + ns),
        (2 + ns, 4 + ns),
        (ns, 2 + ns),
    ]
    first = attention_masks[0]
    assert first[0].nonzero().flatten().tolist() == [1, 2, 3, 4]
    assert first[-1, 1:].all() and not first[:, 0].any()


@pytest.mark.parametrize("length", [41, 64])
def test_tokenformer_global_then_local_visibility(samples, attention_masks, length):
    schema = samples["schema"]
    model = build_model("tokenformer", schema, 16)
    batch = online_batch(schema, {}, [{"movie_id": 24}])
    batch["hist_movie_id"] = torch.tensor([[0] + [1] * (length - 1)])
    model(batch)
    first, second, wide, narrow = attention_masks
    assert torch.equal(first, second)
    assert not first.triu(1).any()
    assert not first[:, len(USER_FIELDS) + 1].any()
    assert first[-1, : len(USER_FIELDS)].all()
    assert wide.size(1) == min(length + 3, 32 + 16 - 1)
    assert wide.size(0) == 16 and narrow.shape == (1, 16)
    for mask, window in ((wide, 32), (narrow, 16)):
        assert mask[-1].sum() == window
        assert mask[-1, -window:].all()
        assert not mask.triu(mask.size(1) - mask.size(0) + 1).any()
