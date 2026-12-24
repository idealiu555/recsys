"""The database owns active ratings. Redis holds replaceable snapshots."""

import json
import logging

import redis
from sqlalchemy import select

from app.config import settings
from app.models import Movie, Rating, User
from recsys.features import USER_FIELDS
from recsys.history import RECENT, preferences

logger = logging.getLogger(__name__)
redis_client = redis.Redis.from_url(
    settings.redis_url, decode_responses=True, socket_timeout=1, socket_connect_timeout=1
)


def rating_history(db, uid):
    ids = db.scalars(
        select(Rating.movie_id)
        .where(Rating.user_id == uid)
        .order_by(Rating.timestamp, Rating.movie_id)
    ).all()
    recent = (
        db.execute(
            select(Rating.rating, Movie.genres)
            .join(Movie, Movie.movie_id == Rating.movie_id)
            .where(Rating.user_id == uid, Rating.movie_id.in_(ids[-RECENT:]))
            .order_by(Rating.timestamp.desc(), Rating.movie_id.desc())
        )
        if ids
        else ()
    )
    return {"hist_movie_ids": ids, **preferences(recent)}


def refresh_profile(db, uid):
    # Serialize snapshot rebuilds. Always read the latest committed state after taking the lock.
    user = db.get(User, uid, with_for_update=True)
    profile = {k: getattr(user, k) for k in USER_FIELDS if k != "user_id"}
    profile["preferred_genres"] = user.preferred_genres or []
    profile.update(rating_history(db, uid))
    try:
        redis_client.set(f"user:{uid}:live", json.dumps(profile))
    except redis.RedisError as exc:
        logger.warning("Cannot refresh cached ratings for %s: %s", uid, exc)
    db.commit()
