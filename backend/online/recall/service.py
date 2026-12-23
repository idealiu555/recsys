"""
召回服务

协调推荐流水线的多通道召回。
从多个来源（嵌入向量、热门趋势等）检索多样化的候选。
"""

import asyncio
import logging
from functools import cache
from itertools import zip_longest
from typing import Any

import redis

from app.config import settings
from online.checkpoints import Checkpoint

from .base import RecallStrategy
from .trending import UserPreferenceRecallStrategy
from .vector import VectorIndex, VectorRecall

logger = logging.getLogger(__name__)


class RecallService:
    """召回服务 - 多通道候选检索"""

    def __init__(self):
        index = Checkpoint("retrieval", VectorIndex)
        # 初始化 Redis
        try:
            self.redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        except (redis.RedisError, ValueError) as e:
            logger.error(f"连接到 Redis 失败: {e}")
            self.redis_client = None

        # 初始化召回策略
        self.strategies: list[RecallStrategy] = [
            UserPreferenceRecallStrategy(),
            VectorRecall(index, "item_embedding_history"),
            VectorRecall(index, "youtube_dnn"),
        ]

        logger.info("召回服务初始化完成, 多通道策略.")

    def _fetch_user_features_from_redis(self, user_id: int) -> dict[str, Any]:
        """从 Redis 获取用户画像和历史"""
        if not self.redis_client:
            return {}

        features = {}
        try:
            # 假设键名: user:{id}:profile (哈希), user:{id}:history (movie_ids 列表)
            profile_key = f"user:{user_id}:profile"
            history_key = f"user:{user_id}:history"

            # 获取画像
            profile = self.redis_client.hgetall(profile_key)
            if profile:
                features.update(profile)

            # 获取历史
            history = self.redis_client.lrange(history_key, 0, -1)
            if history:
                # 如果需要转换为整数（Redis 返回字符串）
                features["hist_movie_ids"] = [int(mid) for mid in history]

            # 如果 frequent_genres 在 Redis 中是字符串（如 "Action,Comedy"），则拆分它
            if "frequent_genres" in features and isinstance(features["frequent_genres"], str):
                features["frequent_genres"] = [
                    g.strip() for g in features["frequent_genres"].split(",") if g.strip()
                ]

        except (redis.RedisError, ValueError) as e:
            logger.error(f"从 Redis 获取用户特征失败: {e}")

        return features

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

    async def recommend(
        self, user_features: dict[str, Any], top_k: int = 50
    ) -> list[dict[str, Any]]:
        profile = {}
        if user_id := user_features.get("user_id"):
            profile = await asyncio.to_thread(self._fetch_user_features_from_redis, user_id)
            for key, value in profile.items():
                if not user_features.get(key):
                    user_features[key] = value

        # The API may supply only recent ratings. Redis has the complete history.
        seen = set(user_features.get("hist_movie_ids") or []) | set(
            profile.get("hist_movie_ids", [])
        )
        results = await asyncio.gather(
            *(strategy.recall(user_features, top_k + len(seen)) for strategy in self.strategies),
            return_exceptions=True,
        )
        sources = []
        for strategy, items in zip(self.strategies, results):
            if isinstance(items, Exception):
                logger.error("%s failed: %s", type(strategy).__name__, items)
                continue
            sources.append([item for item in items if item["movie_id"] not in seen])
        return self._merge_results_round_robin(sources, top_k)


@cache
def get_recall_service() -> RecallService:
    return RecallService()
