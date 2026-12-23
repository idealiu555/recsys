import torch

from offline.dataset import Samples
from recsys.features import FIELDS, online_batch


def test_causal_samples_and_feature_parity(samples):
    assert samples["hist_movie_id"][1:3].tolist() == [[0, 0, 1], [0, 0, 1]]
    assert samples["click"][1:3].tolist() == [0, 1]
    for row, neg in zip(samples["neg_rows"], samples["neg_ids"]):
        seen = (samples["user"] == samples["user"][row]) & (samples["time"] <= samples["time"][row])
        assert neg not in samples["movie"][seen]
    train_set = Samples(samples, retrieval=False)
    assert (
        samples["time"][train_set.rows[train_set.train]].max()
        < samples["time"][train_set.rows[train_set.test]].min()
    )
    _, offline = next(train_set.batches(False, 100, "cpu"))
    online = online_batch(
        samples["schema"],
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
    for field in online:
        assert torch.equal(offline[field][:1], online[field]), field
    unknown = online_batch(samples["schema"], {}, [{"movie_id": 0}])
    assert all(not unknown[k].any() for k in FIELDS)


def test_redis_history_and_genres(redis_client):
    assert redis_client.lrange("user:108:history", 0, -1) == [
        "90",
        "12",
        "83",
        "24",
        "75",
        "56",
        "47",
        "38",
    ]
    assert set(redis_client.hget("user:108:profile", "frequent_genres").split(",")) == {
        "A",
        "B",
        "C",
    }


def test_tied_ratings_use_numeric_movie_order(samples, redis_client):
    # The input is intentionally reversed, while SQL uses timestamp and movie_id.
    assert samples["hist_movie_id"][3].tolist() == [1, 2, 3]
    assert redis_client.lrange("user:108:history", 0, 2) == ["90", "12", "83"]
