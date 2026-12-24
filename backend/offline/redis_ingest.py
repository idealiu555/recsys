"""Bulk refresh of offline profiles, independent of live rating changes."""

import json
import os

import pandas as pd
import redis

from recsys.features import USER_FIELDS
from recsys.history import RECENT, preferences


def ingest_to_redis(movies, ratings, users):
    client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    genres = {int(row.movie_id): row.genres for row in movies.itertuples()}
    histories = ratings.groupby("user_id", sort=False).indices
    movie_ids, scores = ratings.movie_id.to_numpy(), ratings.rating.to_numpy()
    with client.pipeline(transaction=False) as pipe:
        for i, row in enumerate(users.itertuples(), 1):
            uid = int(row.user_id)
            indices = histories.get(uid, [])
            profile = {
                k: str(getattr(row, k))
                for k in USER_FIELDS
                if k != "user_id" and pd.notna(getattr(row, k))
            }
            profile["hist_movie_ids"] = movie_ids[indices].tolist()
            profile.update(
                preferences(
                    (float(scores[j]), genres[movie_ids[j]]) for j in indices[: -RECENT - 1 : -1]
                )
            )
            pipe.set(f"user:{uid}:snapshot", json.dumps(profile))
            if i % 500 == 0:
                pipe.execute()
        pipe.execute()
