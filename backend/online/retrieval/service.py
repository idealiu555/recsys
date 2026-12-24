"""Merge independent, seen-filtered recall channels in alternating order."""

import asyncio
import logging
from typing import Any

import redis
from elasticsearch import ApiError, TransportError

from app.config import settings
from online.checkpoints import Checkpoint
from recsys.history import cached_profile
from recsys.recall import round_robin

from .base import RetrievalStrategy
from .preference import GenrePreference
from .vector import VectorIndex, VectorRetrieval

logger = logging.getLogger(__name__)


class RetrievalService:
    """召回服务 - 多通道候选检索"""

    def __init__(self, directory=None):
        self.index = Checkpoint("retrieval", VectorIndex, directory)
        self.redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self.strategies: list[RetrievalStrategy] = [
            GenrePreference(),
            VectorRetrieval(self.index, "item_embedding_history"),
            VectorRetrieval(self.index, "youtube_dnn"),
        ]

    def _fetch_user_features_from_redis(self, user_id: int) -> dict[str, Any]:
        try:
            return cached_profile(self.redis_client, user_id)
        except redis.RedisError as exc:
            logger.warning("Redis profile unavailable for %s: %s", user_id, exc)
            return {}

    async def user_context(self, features):
        """Prefer request features, retaining all seen IDs for candidate filtering."""
        user = features.copy()
        history = user.pop("seen_movie_ids", None)
        user_id = user.get("user_id")
        if history is None and user_id is not None:
            profile = await asyncio.to_thread(self._fetch_user_features_from_redis, user_id)
            history = profile.get("hist_movie_ids")
            for key, value in profile.items():
                if user.get(key) in (None, []):
                    user[key] = value

        seen = set(user.get("hist_movie_ids") or []) | set(history or [])
        return user, seen

    async def retrieve(self, user, seen, top_k):
        async def candidates(strategy):
            try:
                items = await strategy.retrieve(user, top_k + len(seen))
            except (FileNotFoundError, ApiError, TransportError) as exc:
                logger.warning("%s unavailable: %s", type(strategy).__name__, exc)
                return []
            return [item for item in items if item["movie_id"] not in seen]

        sources = await asyncio.gather(*(candidates(strategy) for strategy in self.strategies))
        return round_robin(sources, top_k)
