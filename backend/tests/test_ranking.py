import asyncio

import pytest
import torch

from offline.deploy import deploy_local
from offline.sampling import ranking_samples
from offline.train import train
from online.ranking import RankingService
from recsys import config
from recsys.artifacts import load
from recsys.features import online_batch
from recsys.models.registry import RANKERS


@pytest.mark.asyncio
async def test_switch_and_refresh(deployed):

    service = RankingService()
    candidates = [{"movie_id": m, "score": 0.3, "recall_type": "test"} for m in deployed]
    user = {"user_id": 108, "hist_movie_ids": [12, 90]}

    async def check(name):
        predictor = load(config.live_dir() / f"{name}.pt", name)
        batch = online_batch(predictor.schema, user, candidates)
        scores = predictor.model(batch).sigmoid().tolist()
        ranked = await service.rank(user, candidates, 3, name)
        assert [c["score"] for c in ranked] == pytest.approx(sorted(scores, reverse=True)[:3])
        assert all(c["recall_score"] == 0.3 and c["recall_type"] == "test" for c in ranked)

    await asyncio.gather(*(check(name) for name in RANKERS))
    assert service.active_strategy == "deepfm"
    assert all(c["score"] == 0.3 for c in candidates)
    first = service.models["fm"].get()
    deploy_local(["fm"])
    assert first is not service.models["fm"].get()
    with pytest.raises(ValueError):
        await service.rank(user, candidates, strategy="typo")
    with pytest.raises(ValueError):
        load(config.live_dir() / "fm.pt", "deepfm")


@pytest.mark.asyncio
async def test_sequence_ranker_plugin(dataset, samples, monkeypatch):

    class SequenceRanker(torch.nn.Module):
        def __init__(self, sizes, dim):
            super().__init__()
            self.movies = torch.nn.Embedding(sizes["movie_id"], dim, padding_idx=0)

        def forward(self, batch):
            history = self.movies(batch["hist_movie_id"]).sum(1)
            return (history * self.movies(batch["movie_id"])).sum(1)

    monkeypatch.setitem(RANKERS, "sequence", SequenceRanker)
    monkeypatch.setattr(config, "DEFAULT_RANKER", "sequence")
    train("sequence", ranking_samples(samples), epochs=1)
    deploy_local(["sequence"])
    service = RankingService()
    assert service.is_ready
    candidate = [{"movie_id": dataset[0]}]
    empty = await service.rank({}, candidate)
    prior = await service.rank({"hist_movie_ids": dataset[:1]}, candidate)
    assert empty[0]["score"] == 0.5 < prior[0]["score"]
