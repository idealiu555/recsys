from unittest.mock import MagicMock

import pytest
import torch

from recsys import config
from recsys.artifacts import load
from recsys.features import online_batch


def test_vector_index(deployed):
    from online.retrieval.vector import VectorIndex

    predictor = load(config.live_dir() / "retrieval.pt", "retrieval")
    index = VectorIndex(predictor)
    user = {"hist_movie_ids": [deployed[1]]}
    assert index.ids == deployed
    torch.testing.assert_close(index.vectors.norm(dim=1), torch.ones(len(deployed)))
    scores = index.vectors @ index.vectors[1]
    result = index.search(user, 100, "item_embedding_history")
    assert [r["movie_id"] for r in result] == [
        deployed[i] for i in scores.argsort(descending=True) if i != 1
    ]
    assert index.search({"hist_movie_ids": [123456]}, 10, "item_embedding_history") == []
    batch = online_batch(predictor.schema, user)
    with torch.no_grad():
        expected = predictor.model(batch)
        for field in ("hist_movie_id", "hist_genres"):
            batch[field] = torch.nn.functional.pad(batch[field], (3, 0))
        torch.testing.assert_close(predictor.model(batch), expected)
        match = (index.vectors @ expected[0]).argmax()
        assert index.search(user, 1, "youtube_dnn")[0]["movie_id"] == deployed[match]


@pytest.mark.asyncio
async def test_all_retrieval_channels_and_filtering(deployed, redis_client, monkeypatch):
    from online.retrieval.preference import es_service
    from online.retrieval.service import RetrievalService

    search = MagicMock()
    search.search.return_value = {
        "hits": {
            "hits": [
                {"_source": {"movie_id": mid, "avg_rating": 8, "genres": ["A"]}} for mid in [90, 29]
            ]
        }
    }
    monkeypatch.setattr(es_service, "client", search)
    service = RetrievalService()
    profile = {"user_id": 108, "hist_movie_ids": [38]}
    user, seen = await service.user_context(profile)
    result = await service.retrieve(user, seen, top_k=10)
    assert user["frequent_genres"]
    assert user["hist_movie_ids"] == [38]
    search.search.assert_called_once()
    assert result[0]["movie_id"] == 29
    assert result[0]["recall_type"] == "user_preference"
    assert len(result) == 4
    assert {item["movie_id"] for item in result} == set(deployed[8:])


@pytest.mark.asyncio
async def test_retrieval_does_not_hide_model_errors(deployed, monkeypatch):
    from online.retrieval import RetrievalService

    service = RetrievalService()
    model = service.index.get().predictor.model

    def fail(batch):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="inference failed"):
        await service.retrieve({}, set(), 5)
