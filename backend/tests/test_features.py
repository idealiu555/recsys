import torch

from offline.dataset import Samples
from recsys.features import FIELDS, online_batch


def test_causal_samples_and_feature_parity(samples):
    assert samples["hist_movie_id"][1:3].tolist() == [[0, 0, 1], [0, 0, 1]]
    assert samples["positive"][1:3].tolist() == [0, 1]
    train_set = Samples(samples, retrieval=False)
    assert (
        samples["time"][train_set.rows[train_set.train]].max()
        < samples["time"][train_set.rows[train_set.test]].min()
    )
    _, offline = next(train_set.batches(train_set.validation, 100, "cpu"))
    online = online_batch(
        train_set.schema,
        {
            "user_id": 108,
            "age": "25",
            "gender": "F",
            "occupation": 0,
            "zip_code": "01234",
            "hist_movie_ids": [90, 12, 83, 24, 75, 56],
        },
        [{"movie_id": 47}],
    )
    assert offline.keys() == online.keys()
    assert "hist_genres" not in online
    for field in online:
        assert torch.equal(offline[field][:1], online[field]), field
    unknown = online_batch(samples["schema"], {}, [{"movie_id": 0}])
    assert all(not unknown[k].any() for k in FIELDS)


def test_retrieval_retains_flattened_genres(samples):
    batch = online_batch(samples["schema"], {"hist_movie_ids": [90, 12, 83]})
    assert torch.equal(batch["hist_genres"][0], samples["hist_genres"][3])


def test_redis_history_and_genres(redis_client):
    from recsys.history import cached_profile

    profile = cached_profile(redis_client, 108)
    assert profile["hist_movie_ids"] == [90, 12, 83, 24, 75, 56, 47, 38]
    assert set(profile["frequent_genres"]) == {"A", "B", "C"}


def test_tied_ratings_use_numeric_movie_order(samples, redis_client):
    # The input is intentionally reversed, while SQL uses timestamp and movie_id.
    assert samples["hist_movie_id"][3].tolist() == [1, 2, 3]
    from recsys.history import cached_profile

    assert cached_profile(redis_client, 108)["hist_movie_ids"][:3] == [90, 12, 83]


def test_untrained_movie_fields_are_masked_in_training_and_serving(raw_data):
    from offline.preprocess import prepare

    movies, ratings, users = raw_data
    movies.at[6, "genres"] = ["Late"]
    movies.loc[6, ["startYear", "isAdult"]] = ["2025", 1]
    data = prepare(movies, ratings, users, length=3)
    ranking = Samples(data, False)
    offline = ranking.batch(torch.tensor([6]), torch.tensor([7]), "cpu")
    online = online_batch(
        ranking.schema,
        {},
        [{"movie_id": 47}, {"movie_id": 999, "year": 2025, "isAdult": 1, "genres": ["Late"]}],
    )
    for key in ("movie_id", "genres", "startYear", "isAdult"):
        assert not offline[key].any() and not online[key].any()

    retrieval = Samples(data, True)
    offline = retrieval.batch(torch.tensor([7]), None, "cpu", retrieval=True)
    online = online_batch(retrieval.schema, {"hist_movie_ids": [75, 56, 47]})
    assert offline["hist_genres"][0, -1] == 0
    assert torch.equal(offline["hist_genres"], online["hist_genres"])


def test_missing_year_genres_and_profile_are_consistent(raw_data):
    from offline.preprocess import prepare
    from offline.replay import catalog
    from recsys.history import parse_genres

    assert parse_genres(" A | |B ") == ["A", "B"]
    assert parse_genres(["(no genres listed)", r"\N"]) == []
    movies, ratings, users = raw_data
    movies.loc[0, "startYear"] = r"\N"
    users.loc[0, "zip_code"] = None
    data = prepare(movies, ratings, users)
    samples = Samples(data, False)
    assert samples.profiles[1, -1] == 0
    assert samples.items[1, -1] == 0
    assert catalog(data, samples.train)[0]["year"] is None
