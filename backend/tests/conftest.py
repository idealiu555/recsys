import fakeredis
import pandas as pd
import pytest
import torch

from offline.dataset import Samples
from offline.deploy import deploy_local
from offline.preprocess import load_raw_data, prepare
from offline.redis_ingest import ingest_to_redis
from offline.sampling import ranking_samples
from offline.train import train
from recsys import config
from recsys.models.registry import RANKERS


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
    return movies


@pytest.fixture
def raw_data(dataset):
    return load_raw_data()


@pytest.fixture
def samples(raw_data):
    return prepare(*raw_data, length=3)


@pytest.fixture
def redis_client(raw_data, monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr("redis.Redis.from_url", lambda *a, **kw: client)
    ingest_to_redis(*raw_data)
    return client


@pytest.fixture
def deployed(dataset, raw_data):
    # Ensure all catalog items have training support for the serving tests.
    movies, ratings, users = raw_data
    users = pd.concat([users, users.iloc[:1].assign(user_id="310")], ignore_index=True)
    extra = pd.DataFrame(
        {"user_id": 310, "movie_id": dataset, "rating": 8, "timestamp": range(-12, 0)}
    )
    ratings = pd.concat([ratings, extra], ignore_index=True)
    samples = prepare(movies, ratings, users, length=3)
    names = ["retrieval", *RANKERS]
    ranking = ranking_samples(samples)
    for name in names:
        dataset_view = Samples(samples, True) if name == "retrieval" else ranking
        metrics = train(name, dataset_view, epochs=1, size=5)
        assert metrics["epoch"] == 1
        for split in ("validation", "test"):
            if name == "retrieval":
                assert 0 <= metrics[split]["recall@10"] <= 1
            else:
                assert 0 <= metrics[split]["observed"]["logloss"] < float("inf")
    deploy_local(names)
    return dataset
