"""Store raw identifiers in chronological order for the online pipeline."""

import os
from collections import Counter

import redis

from offline.feature.prepare import load_raw_data
from recsys.features import USER_FIELDS


def ingest_to_redis(flush=False):
    movies, ratings, users = load_raw_data()
    client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    client.ping()
    if flush:
        client.flushdb()
    genres = {int(row.movie_id): row.genres for row in movies.itertuples()}
    histories = (
        ratings.sort_values("timestamp", kind="stable").groupby("user_id").movie_id.agg(list)
    )
    histories = {int(uid): list(map(int, ids)) for uid, ids in histories.items()}
    with client.pipeline() as pipe:
        for i, row in enumerate(users.itertuples(), 1):
            uid = int(row.user_id)
            ids = histories.get(uid, [])
            counts = Counter(g for mid in ids for g in genres[mid] if g)
            profile = {k: str(getattr(row, k)) for k in USER_FIELDS if k != "user_id"}
            profile["frequent_genres"] = ",".join(g for g, _ in counts.most_common(3))
            pipe.hset(f"user:{uid}:profile", mapping=profile)
            key = f"user:{uid}:history"
            pipe.delete(key)
            if ids:
                pipe.rpush(key, *ids)
            if i % 500 == 0:
                pipe.execute()
        pipe.execute()
