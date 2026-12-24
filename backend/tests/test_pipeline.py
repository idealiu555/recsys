from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from httpx import ASGITransport, AsyncClient

from recsys import config


@pytest.mark.asyncio
async def test_http_pipeline(deployed, monkeypatch):
    from app.api.deps import get_db
    from app.main import app
    from online.pipeline import get_pipeline

    db = MagicMock()
    db.query.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(movie_id=m, genres=["A"], is_adult=0, year=2001, title=str(m))
        for m in deployed
    ]
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    history = deployed[:5]

    async def post(name=None, *, cold=False):
        params = {"top_k": 3}
        if name is not None:
            params["ranking_model"] = name
        return await client.post(
            "/api/recommendations/recommend",
            params=params,
            json={"hist_movie_ids": [] if cold else history},
        )

    try:
        for name in ("fm", "deepfm", "onetrans", "tokenformer", None):
            db.query.reset_mock()
            response = await post(name)
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["ranking_strategy"] == (name or "deepfm")
            assert data["recall_count"] == len(deployed) - len(history)
            assert len(data["items"]) == 3
            db.query.assert_called_once()
            assert data["items"][0]["poster_url"].startswith("/api/posters/")
            assert not set(history).intersection(x["movie_id"] for x in data["items"])
        assert (await post("not_registered")).status_code == 422
        with monkeypatch.context() as patch:
            model = get_pipeline().ranking_service.models["deepfm"].get().model
            patch.setattr(
                model, "forward", lambda batch: torch.full((len(batch["movie_id"]),), float("inf"))
            )
            with pytest.raises(ValueError, match="invalid scores"):
                await post()
        with monkeypatch.context() as patch:
            cold = get_pipeline().cold_start_service
            patch.setattr(
                cold,
                "recommend",
                AsyncMock(
                    return_value=[
                        {"movie_id": deployed[0], "score": 0.8, "cold_start_type": "popular_recent"}
                    ]
                ),
            )
            data = (await post(cold=True)).json()
            assert data["ranking_strategy"] == "cold_start"
            assert data["items"][0]["recall_type"] == "popular_recent"
        (config.live_dir() / "deepfm.pt").unlink()
        assert (await post("deepfm")).status_code == 503
        assert (await post()).json()["ranking_strategy"] == "fallback"
        assert (await post("fm")).json()["ranking_strategy"] == "fm"
    finally:
        await client.aclose()


def test_partial_profile_preserves_request_fields():
    from app.api.v1.endpoints.recommendations import (
        UserFeaturesRequest,
        enrich_user_features,
    )

    db = MagicMock()
    db.scalars.return_value.all.return_value = []
    viewer = SimpleNamespace(
        user_id=1,
        age="18-24",
        gender="F",
        occupation="artist",
        zip_code="98765",
        preferred_genres=["A"],
    )
    request = UserFeaturesRequest(user_id=1, hist_movie_ids=[12], gender="M", preferred_genres=[])
    user = enrich_user_features(request, db, viewer)
    assert user["gender"] == "M"
    assert user["preferred_genres"] == []
    assert user["age"] == "18-24"
    assert user["occupation"] == "artist"
    assert user["zip_code"] == "98765"


@pytest.mark.asyncio
async def test_cached_history_precedes_cold_start(deployed, redis_client, monkeypatch):
    from online.pipeline import RecommendationPipeline
    from online.retrieval.preference import es_service

    monkeypatch.setattr(es_service, "client", None)
    pipeline = RecommendationPipeline()
    cold = AsyncMock(return_value=[])
    monkeypatch.setattr(pipeline.cold_start_service, "recommend", cold)
    for history in ([], [38]):
        user = {"user_id": 108, "hist_movie_ids": history}
        result = await pipeline.recommend(user)
        cold.assert_not_awaited()
        assert user == {"user_id": 108, "hist_movie_ids": history}
        assert result.ranking_strategy == "deepfm"
        assert {item.movie_id for item in result.items} == set(deployed[8:])

    redis_client.set("user:108:live", '{"hist_movie_ids":[90,12]}')
    result = await pipeline.recommend({"user_id": 108, "hist_movie_ids": [38]})
    assert result.is_cold_start
    assert set(cold.await_args.args[0]["hist_movie_ids"]) == {90, 12, 38}


def test_db_history_keeps_chronology_beyond_fifty_events():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.api.v1.endpoints.recommendations import (
        UserFeaturesRequest,
        enrich_user_features,
    )
    from app.models import Rating

    engine = create_engine("sqlite://")
    Rating.__table__.create(engine)
    with Session(engine) as db:
        db.connection().exec_driver_sql(
            "CREATE TABLE movies (movie_id integer primary key, genres text, created_by integer, rating_count integer)"
        )
        db.add_all(
            Rating(user_id=1, movie_id=i, timestamp=(61 - i) // 2, rating=7)
            for i in range(60, 0, -1)
        )
        request = UserFeaturesRequest(
            user_id=1, gender="F", age=25, occupation="0", zip_code="0", preferred_genres=[]
        )
        history = enrich_user_features(request, db, SimpleNamespace(user_id=1))["hist_movie_ids"]
        assert len(history) == 60
        assert history[:5] == [60, 58, 59, 56, 57]
