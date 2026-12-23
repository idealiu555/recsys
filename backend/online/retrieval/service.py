"""Merge independent, seen-filtered recall channels in alternating order."""

import asyncio
import logging
from itertools import zip_longest
from typing import Any

import redis
from elasticsearch import ApiError, TransportError

from app.config import settings
from online.checkpoints import Checkpoint

from .base import RetrievalStrategy
from .preference import GenrePreference
from .vector import VectorIndex, VectorRetrieval

logger = logging.getLogger(__name__)


class RetrievalService:
    """召回服务 - 多通道候选检索"""

    def __init__(self):
        self.index = Checkpoint("retrieval", VectorIndex)
        self.redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self.strategies: list[RetrievalStrategy] = [
            GenrePreference(),
            VectorRetrieval(self.index, "item_embedding_history"),
            VectorRetrieval(self.index, "youtube_dnn"),
        ]

    def _fetch_user_features_from_redis(self, user_id: int) -> dict[str, Any]:
        try:
            with self.redis_client.pipeline(transaction=False) as pipe:
                pipe.hgetall(f"user:{user_id}:profile")
                pipe.lrange(f"user:{user_id}:history", 0, -1)
                profile, history = pipe.execute()
        except redis.RedisError as exc:
            logger.warning("Redis profile unavailable for %s: %s", user_id, exc)
            return {}
        profile["hist_movie_ids"] = list(map(int, history))
        if genres := profile.get("frequent_genres"):
            profile["frequent_genres"] = genres.split(",")
        return profile

    @staticmethod
    def _merge_results_round_robin(sources, top_k):
        """Alternate channel order each round, keeping each movie once."""
        result = {}
        for turn, group in enumerate(zip_longest(*sources)):
            for item in reversed(group) if turn % 2 else group:
                if item is not None:
                    result.setdefault(item["movie_id"], item)
                if len(result) >= top_k:
                    return list(result.values())
        return list(result.values())

    async def user_context(self, features):
        """Prefer request features, retaining all seen IDs for candidate filtering."""
        user = features.copy()
        profile = {}
        if user_id := user.get("user_id"):
            profile = await asyncio.to_thread(self._fetch_user_features_from_redis, user_id)
            for key, value in profile.items():
                if user.get(key) in (None, []):
                    user[key] = value

        seen = set(user.get("hist_movie_ids") or []) | set(profile.get("hist_movie_ids", []))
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
        return self._merge_results_round_robin(sources, top_k)
