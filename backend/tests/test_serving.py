from unittest.mock import MagicMock, patch

import pytest
import torch

from offline.dataset import Samples
from online.cold_start.service import ColdStartService
from online.reranking import disperse
from recsys.features import online_batch


def test_partial_movie_update_and_failed_probe(monkeypatch):
    from app.api.v1.endpoints import health
    from app.services.elasticsearch_service import es_service

    client = MagicMock()
    monkeypatch.setattr(es_service, "client", client)
    client.options.return_value = client
    changes = {"avg_rating": None, "rating_count": 0}
    assert es_service.update_movie(2, changes)
    assert client.update.call_args.kwargs["doc"] == changes
    client.ping.return_value = False
    with patch.object(health.Redis, "from_url"):
        status = health.health_check(MagicMock())
    assert status.status == "degraded" and status.elasticsearch == "unhealthy"


@pytest.mark.asyncio
@pytest.mark.parametrize("k", [1, 3, 20])
async def test_cold_fill_without_feedback(monkeypatch, k):
    calls = []

    async def search(name, tags, size):
        calls.append(name)
        return [{"movie_id": i} for i in range(1, size + 1)]

    monkeypatch.setattr("online.cold_start.service.search", search)
    service = ColdStartService()
    user = {"user_id": 4, "preferred_genres": ["A"], "hist_movie_ids": [1]}
    result = await service.recommend(user, k)
    assert "ucb_genre" not in calls
    assert {x["movie_id"] for x in result} == set(range(2, k + 2))
    await service.recommend(dict(user, genre_stats={"A": (1, 0.7)}), k)
    assert "ucb_genre" in calls


def test_dispersion_preserves_legal_order_and_reserves_separator():
    def order(seq):
        return "".join(x["genres"][0] for x in disperse([{"genres": [g]} for g in seq]))

    assert order("ABBC") == "ABBC"
    assert order("ABBB") == "BABB"
    movies = [{"genres": [g], "year": y} for g, y in zip("AAAB", [1991, 2001, 2011, 2012])]
    assert disperse(movies) == [movies[i] for i in [0, 1, 3, 2]]


def test_unseen_ids_are_zero_in_batches_and_serving(samples):
    samples["time"][8:] += 100
    samples["time"][8:] = 101
    samples["time"][7] = 100
    view = Samples(samples, False)
    b = view.batch(torch.tensor([15]), torch.tensor([12]), "cpu")
    online = online_batch(view.schema, {"user_id": 209}, [{"movie_id": 21}])
    assert b["user_id"].item() == online["user_id"].item() == 0
    assert b["movie_id"].item() == online["movie_id"].item() == 0
    assert b["genres"].item() == online["genres"].item() != 0
    assert samples["user"][15] != 0


@pytest.fixture
def movie_db(monkeypatch):
    from sqlalchemy import JSON, create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from app.models import Movie, Rating, User

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    monkeypatch.setattr(Movie.__table__.c.genres, "type", JSON())
    monkeypatch.setattr(User.__table__.c.preferred_genres, "type", JSON())
    for cls in User, Movie, Rating:
        cls.__table__.create(engine)
    with Session(engine, autoflush=False) as db:
        yield db
    engine.dispose()


def test_rating_edits_replace_rewards_and_survive_ingestion(
    monkeypatch, redis_client, raw_data, movie_db
):
    from app.api.v1.endpoints import ratings
    from app.api.v1.endpoints.users import update_user_profile
    from app.models import Movie, User
    from app.schemas import UserUpdate
    from offline.redis_ingest import ingest_to_redis
    from recsys.history import cached_profile

    monkeypatch.setattr("app.services.feedback.redis_client", redis_client)
    update = MagicMock()
    monkeypatch.setattr(ratings.es_service, "update_movie", update)
    db = movie_db
    db.add_all(
        [
            User(user_id=108, email="a@example.org", username="viewer"),
            Movie(movie_id=90, title="A", genres=["Drama"]),
        ]
    )
    db.commit()
    for score in [8, 3, 3]:
        ratings.change_rating(db, 108, 90, score)
    profile = cached_profile(redis_client, 108)
    assert profile["hist_movie_ids"] == [90]
    assert profile["genre_stats"] == {"Drama": [1, 0.3]}
    update.assert_called_with(90, {"avg_rating": 3, "rating_count": 1})
    user = update_user_profile(UserUpdate(preferred_genres=["Comedy"]), db.get(User, 108), db)
    assert user.frequent_genres == ["Drama"]
    assert cached_profile(redis_client, 108)["preferred_genres"] == ["Comedy"]
    ratings.change_rating(db, 108, 90, None)
    ingest_to_redis(*raw_data)
    assert cached_profile(redis_client, 108)["hist_movie_ids"] == []
    assert not cached_profile(redis_client, 108)["genre_stats"]
    update.assert_called_with(90, {"avg_rating": None, "rating_count": 0})


@pytest.mark.asyncio
async def test_recommendation_identity(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from app.api.deps import get_db
    from app.core.auth import optional_user
    from app.main import app
    from app.models import User

    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: MagicMock())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        url = "/api/recommendations/recommend"
        assert (await client.post(url, json={"user_id": 1})).status_code == 401
        monkeypatch.setitem(app.dependency_overrides, optional_user, lambda: User(user_id=2))
        assert (await client.post(url, json={"user_id": 1})).status_code == 403


@pytest.mark.asyncio
async def test_exploration_filters_seen_and_deduplicates(monkeypatch):
    from unittest.mock import AsyncMock

    from online.pipeline import PipelineConfig, RecommendationPipeline

    pipeline = RecommendationPipeline()
    monkeypatch.setattr(
        pipeline.retrieval_service,
        "retrieve",
        AsyncMock(return_value=[{"movie_id": 6, "score": 1, "recall_type": "vector"}]),
    )
    result = await pipeline.recommend(
        {"hist_movie_ids": [1, 2, 3, 4, 5], "fresh_movie_ids": [1, 6, 7]},
        config=PipelineConfig(recall_top_k=2, enable_ranking=False),
    )
    assert [(item.movie_id, item.recall_type) for item in result.items] == [
        (6, "vector"),
        (7, "fresh"),
    ]


def test_unseen_zip_is_masked_but_shared_fields_survive(raw_data):
    from offline.preprocess import prepare

    movies, ratings, users = raw_data
    users.loc[1, "zip_code"] = "99999"
    ratings.loc[ratings.user_id == 209, "timestamp"] += 100
    ratings.loc[ratings.user_id == 209, "timestamp"] = 101
    ratings.loc[7, "timestamp"] = 100
    samples = Samples(prepare(movies, ratings, users), False)
    batch = online_batch(samples.schema, {"user_id": 209, "zip_code": "99999", "gender": "F"})
    assert samples.profiles[2, -1] == batch["zip_code"].item() == 0
    assert samples.profiles[2, 1] == batch["gender"].item() != 0


def test_exploration_does_not_hide_rated_genres():
    from recsys.recall import ucb_genres

    tags = list("ABCDEFGH")
    assert "H" in ucb_genres({"H": (1, 1)}, tags)
    assert "H" not in ucb_genres({"H": (1, 0.1)}, tags)


def test_index_reports_partial_failure_and_uses_only_mapped_fields(monkeypatch):
    from app.models import Movie
    from app.services.elasticsearch_service import es_service
    from scripts import index_movies_elasticsearch as script

    movie = Movie(movie_id=9, title="A", genres=["Drama"], created_by=7)
    session = MagicMock()
    session.return_value.__enter__.return_value.scalars.return_value = [movie]
    monkeypatch.setattr(script, "SessionLocal", session)
    monkeypatch.setattr(es_service, "client", MagicMock())
    with patch("app.services.elasticsearch_service.bulk", return_value=(0, 1)) as bulk:
        assert not script.index_movies()
        (action,) = bulk.call_args.args[1]
        assert action["_id"] == 9
        assert action["_source"]["genres"] == ["Drama"]
        assert "created_by" not in action["_source"]
        bulk.return_value = (1, 0)
        assert script.index_movies()


@pytest.mark.asyncio
async def test_stale_hits_and_missing_fresh_movie_do_not_consume_slots(monkeypatch):
    from unittest.mock import AsyncMock

    from online.pipeline import PipelineConfig, RecommendationPipeline

    async def popular(user, top_k):
        return [
            {"movie_id": mid, "cold_start_type": "popular_recent", "score": 0.8}
            for mid in range(1, top_k + 1)
        ]

    pipeline = RecommendationPipeline()
    monkeypatch.setattr(pipeline.cold_start_service, "recommend", popular)
    result = await pipeline.recommend(
        {"fresh_movie_ids": [9]},
        AsyncMock(return_value={2: {"genres": ["A"]}, 3: {"genres": ["B"]}}),
        PipelineConfig(cold_start_top_k=2),
    )
    assert result.recall_count == 2
    assert [item.movie_id for item in result.items] == [2, 3]


@pytest.mark.asyncio
async def test_admin_movie_and_authenticated_recommendations(movie_db, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from app.api.deps import get_db
    from app.core.security import create_access_token
    from app.main import app
    from app.models import Movie, User
    from app.services.elasticsearch_service import es_service

    db = movie_db
    db.add(User(user_id=1, is_superuser=1))
    db.commit()
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    monkeypatch.setattr(es_service, "client", None)
    token = create_access_token({"sub": "1"})
    headers = {"Authorization": f"Bearer {token}"}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        invalid = await client.post("/api/movies", data={"movie_data": "[]"})
        assert invalid.status_code == 400
        created = await client.post(
            "/api/movies", data={"movie_data": '{"title":"New", "genres":null}'}
        )
        assert created.status_code == 201, created.text
        mid = created.json()["movie_id"]
        assert db.get(Movie, mid).created_by == 1
        assert (await client.get(f"/api/movies/{mid}")).json() == created.json()
        url = "/api/recommendations/recommend"
        result = await client.post(url, json={})
        assert result.status_code == 200, result.text
        assert result.json()["items"][0]["movie_id"] == mid
        assert (await client.post(url, json={"hist_movie_ids": [mid]})).json()["items"] == []
        assert (await client.post(url, json={"user_id": 2})).status_code == 403
