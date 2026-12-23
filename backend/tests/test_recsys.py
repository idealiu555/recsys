import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import fakeredis
import pandas as pd
import pytest
import torch
from httpx import ASGITransport, AsyncClient

from offline.feature.prepare import prepare
from offline.storage.local_deploy import deploy_local
from offline.storage.redis_ingest import ingest_to_redis
from offline.training.train import Samples, train
from recsys import config
from recsys.artifacts import load
from recsys.features import FIELDS, online_batch
from recsys.models import RANKERS


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(config, "DEPLOY", tmp_path / "live")
    monkeypatch.setattr(config, "DEFAULT_RANKER", "deepfm")
    movies = [90, 12, 83, 24, 75, 56, 47, 38, 29, 10, 11, 21]
    pd.DataFrame(
        {
            "movie_id": list(map(str, movies)),
            "genres": ["A|B", "C"] * 6,
            "startYear": "2001",
            "isAdult": 0.0,
        }
    ).to_pickle(tmp_path / "movies.pkl")
    pd.DataFrame(
        {
            "user_id": ["108", "209"],
            "gender": "F",
            "age": 25,
            "occupation": "0",
            "zip_code": "01234",
        }
    ).to_pickle(tmp_path / "users.pkl")
    events = [
        (str(uid), str(mid), score, str(t))
        for uid in [108, 209]
        for mid, score, t in zip(movies, [8, 2, 9, 7, 10, 8, 3, 9], [1, 2, 2, 4, 5, 6, 10, 11])
    ]
    pd.DataFrame(events[::-1], columns=["user_id", "movie_id", "rating", "timestamp"]).to_pickle(
        tmp_path / "ratings.pkl"
    )
    prepare(length=3)
    return movies


@pytest.fixture
def deployed(dataset):
    names = ["retrieval", *RANKERS]
    for name in names:
        metrics = train(name, epochs=1, size=5)
        assert all(v is not None and 0 <= v <= 1 for v in metrics.values())
    deploy_local(names)
    return dataset


def test_causal_samples_and_feature_parity(dataset):
    data = torch.load(config.WORK / "samples.pt", weights_only=True)
    assert data["hist_movie_id"][1:3].tolist() == [[0, 0, 1], [0, 0, 1]]
    assert data["click"][1:3].tolist() == [1, 0]
    for row, neg in zip(data["neg_rows"], data["neg_ids"]):
        seen = (data["user"] == data["user"][row]) & (data["time"] <= data["time"][row])
        assert neg not in data["movie"][seen]
    train_set = Samples(data, False)
    assert (
        data["time"][train_set.rows[train_set.train]].max()
        < data["time"][train_set.rows[train_set.test]].min()
    )
    _, offline = next(train_set.batches(False, 100, "cpu"))
    online = online_batch(
        data["schema"],
        {
            "user_id": 108,
            "age": "25",
            "gender": "F",
            "occupation": 0,
            "zip_code": "01234",
            "hist_movie_ids": [90, 83, 12, 24, 75, 56],
        },
        [{"movie_id": 47}],
    )
    for field in online:
        assert torch.equal(offline[field][:1], online[field]), field
    unknown = online_batch(data["schema"], {}, [{"movie_id": 0}])
    assert all(not unknown[k].any() for k in FIELDS)


def test_redis_history_and_genres(dataset, monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr("redis.Redis.from_url", lambda *a, **kw: client)
    ingest_to_redis()
    assert client.lrange("user:108:history", 0, -1) == [
        "90",
        "83",
        "12",
        "24",
        "75",
        "56",
        "47",
        "38",
    ]
    assert set(client.hget("user:108:profile", "frequent_genres").split(",")) == {"A", "B", "C"}


@pytest.mark.asyncio
async def test_switch_and_refresh(deployed):
    from online.ranking import RankingService

    service = RankingService()
    candidates = [{"movie_id": m, "score": 0.3, "recall_type": "test"} for m in deployed]
    user = {"user_id": 108, "hist_movie_ids": [12, 90]}

    async def check(name):
        predictor = load(config.DEPLOY / f"{name}.pt", name)
        batch = online_batch(predictor.schema, user, candidates)
        scores = predictor.model(batch).sigmoid().tolist()
        ranked = await service.rank(user, candidates, 3, name)
        assert [c["score"] for c in ranked] == pytest.approx(sorted(scores, reverse=True)[:3])
        assert all(c["recall_score"] == 0.3 and c["recall_type"] == "test" for c in ranked)

    await asyncio.gather(check("fm"), check("deepfm"))
    assert service.active_strategy == "deepfm"
    assert all(c["score"] == 0.3 for c in candidates)
    first = service.models["fm"].get()
    deploy_local(["fm"])
    assert first is not service.models["fm"].get()
    with pytest.raises(ValueError):
        await service.rank(user, candidates, strategy="typo")
    with pytest.raises(ValueError):
        load(config.DEPLOY / "fm.pt", "deepfm")


@pytest.mark.asyncio
async def test_http_pipeline(deployed, monkeypatch):
    from app.api.deps import get_db
    from app.main import app
    from online.pipeline import get_pipeline
    from online.ranking import get_ranking_service
    from online.recall import get_recall_service

    for getter in (get_pipeline, get_ranking_service, get_recall_service):
        getter.cache_clear()
    db = MagicMock()
    db.query.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(movie_id=m, genres=["A"], year=2001, title=str(m)) for m in deployed
    ]
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    history = deployed[:5]

    async def post(name=None):
        params = {"top_k": 3}
        if name is not None:
            params["ranking_model"] = name
        return await client.post(
            "/api/recommendations/recommend", params=params, json={"hist_movie_ids": history}
        )

    try:
        for name in ("fm", "deepfm", None):
            response = await post(name)
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["ranking_strategy"] == (name or "deepfm")
            assert data["recall_count"] == len(deployed) - len(history)
            assert len(data["items"]) == 3
            assert not set(history).intersection(x["movie_id"] for x in data["items"])
        assert (await post("not_registered")).status_code == 422
        (config.DEPLOY / "deepfm.pt").unlink()
        assert (await post("deepfm")).status_code == 503
        assert (await post()).json()["ranking_strategy"] == "fallback"
        assert (await post("fm")).json()["ranking_strategy"] == "fm"
    finally:
        await client.aclose()
        for getter in (get_pipeline, get_ranking_service, get_recall_service):
            getter.cache_clear()


def test_fm_equals_explicit_pairwise_sum():
    from itertools import combinations

    from recsys.models import FM

    model = FM(dict.fromkeys(FIELDS, 4), dim=3)
    batch = {field: torch.tensor([0, 1, 2]) for field in FIELDS}
    factors = [layer(batch[k]) for layer, k in zip(model.factors, FIELDS)]
    linear = sum(layer(batch[k]).squeeze(-1) for layer, k in zip(model.linear, FIELDS))
    expected = linear + sum((a * b).sum(-1) for a, b in combinations(factors, 2))
    torch.testing.assert_close(model(batch), expected)
    assert model(batch)[0].item() == 0


def test_vector_index(deployed):
    from online.recall.vector import VectorIndex

    predictor = load(config.DEPLOY / "retrieval.pt", "retrieval")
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
async def test_sequence_ranker_plugin(dataset, monkeypatch):
    from online.ranking import RankingService

    class SequenceRanker(torch.nn.Module):
        def __init__(self, sizes, dim):
            super().__init__()
            self.movies = torch.nn.Embedding(sizes["movie_id"], dim, padding_idx=0)

        def forward(self, batch):
            history = self.movies(batch["hist_movie_id"]).sum(1)
            return (history * self.movies(batch["movie_id"])).sum(1)

    monkeypatch.setitem(RANKERS, "sequence", SequenceRanker)
    monkeypatch.setattr(config, "DEFAULT_RANKER", "sequence")
    train("sequence", epochs=1)
    deploy_local(["sequence"])
    service = RankingService()
    assert service.is_ready
    candidate = [{"movie_id": dataset[0]}]
    empty = await service.rank({}, candidate)
    prior = await service.rank({"hist_movie_ids": dataset[:1]}, candidate)
    assert empty[0]["score"] == 0.5 < prior[0]["score"]


@pytest.mark.asyncio
async def test_all_recall_channels_and_filtering(deployed, monkeypatch):
    from online.recall.service import RecallService
    from online.recall.trending import es_service

    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr("redis.Redis.from_url", lambda *a, **kw: client)
    ingest_to_redis()
    search = MagicMock()
    search.search.return_value = {
        "hits": {
            "hits": [
                {"_source": {"movie_id": mid, "avg_rating": 8, "genres": ["A"]}} for mid in [90, 29]
            ]
        }
    }
    monkeypatch.setattr(es_service, "client", search)
    service = RecallService()
    profile = {"user_id": 108, "hist_movie_ids": [38]}
    result = await service.recommend(profile, top_k=10)
    assert profile["frequent_genres"]
    search.search.assert_called_once()
    assert result[0]["movie_id"] == 29
    assert result[0]["recall_type"] == "user_preference"
    assert len(result) == 4
    assert {item["movie_id"] for item in result} == set(deployed[8:])


def test_invalid_deploy_keeps_previous_files(deployed):
    before = (config.DEPLOY / "fm.pt").read_bytes()
    (config.WORK / "saved_models/fm.pt").write_bytes((config.DEPLOY / "deepfm.pt").read_bytes())
    with pytest.raises(ValueError, match="Expected fm"):
        deploy_local(["retrieval", "fm"])
    assert (config.DEPLOY / "fm.pt").read_bytes() == before
