"""Route requests through cold start or retrieval, then share enrichment and reranking."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.services.elasticsearch_service import es_service
from online.cold_start import ColdStartService
from online.ranking import RankerNotDeployed, RankingService
from online.reranking import disperse
from online.retrieval import RetrievalService
from recsys import config
from recsys.recall import COLD_THRESHOLD

ItemFeaturesProvider = Callable[[list[int]], Awaitable[dict[int, dict[str, Any]]]]


@dataclass
class PipelineConfig:
    recall_top_k: int = 100
    ranking_top_k: int = 20
    ranking_strategy: str | None = None
    enable_ranking: bool = True
    enable_reranking: bool = True
    enable_cold_start: bool = True
    cold_start_threshold: int = COLD_THRESHOLD
    cold_start_top_k: int = 20


@dataclass
class RecommendationItem:
    movie_id: int
    score: float
    recall_score: float
    recall_type: str


@dataclass
class RecommendationResult:
    items: list[RecommendationItem] = field(default_factory=list)
    recall_count: int = 0
    ranking_strategy: str = "none"
    reranking_strategies: list[str] = field(default_factory=list)
    is_cold_start: bool = False


class RecommendationPipeline:
    def __init__(self, directory=None):
        self.retrieval_service = RetrievalService(directory)
        self.ranking_service = RankingService(directory)
        self.cold_start_service = ColdStartService()

    async def recommend(
        self,
        user_features: dict[str, Any],
        item_features_provider: ItemFeaturesProvider | None = None,
        config: PipelineConfig | None = None,
    ) -> RecommendationResult:
        cfg = config or PipelineConfig()
        user, seen = await self.retrieval_service.user_context(user_features)
        cold = cfg.enable_cold_start and len(seen) < cfg.cold_start_threshold
        if cold:
            user["hist_movie_ids"] = list(seen)
            # Hydrate a few extra hits so stale documents don't consume cold-start slots.
            limit = cfg.cold_start_top_k
            size = limit + min(limit, 10) if item_features_provider else limit
            candidates = await self.cold_start_service.recommend(user, top_k=size)
        else:
            limit = cfg.recall_top_k
            candidates = await self.retrieval_service.retrieve(user, seen, limit)

        # Keep fresh candidates separate until stale hits have been removed.
        excluded = seen | {item["movie_id"] for item in candidates}
        fresh = [mid for mid in user.get("fresh_movie_ids", []) if mid not in excluded]
        channel = "cold_start_type" if cold else "recall_type"
        fresh = [
            {"movie_id": mid, "score": 0.0, channel: "fresh"}
            for mid in fresh[: max(1, limit // 20)]
        ]

        if (candidates or fresh) and item_features_provider:
            features = await item_features_provider([c["movie_id"] for c in candidates + fresh])

            def hydrate(items):
                return [
                    {**c, **features[c["movie_id"]]} for c in items if c["movie_id"] in features
                ]

            candidates, fresh = hydrate(candidates), hydrate(fresh)

        candidates = candidates[: limit - len(fresh)] + fresh
        result = RecommendationResult(
            ranking_strategy="cold_start" if cold else "none",
            is_cold_start=cold,
            recall_count=len(candidates),
        )
        if not candidates:
            return result

        if not cold:
            candidates, result.ranking_strategy = await self._rank(user, candidates, cfg)

        if cfg.enable_reranking:
            candidates = disperse(candidates)
            result.reranking_strategies = ["genre_dispersion", "decade_dispersion"]

        result.items = [
            RecommendationItem(
                movie_id=c["movie_id"],
                score=c["score"],
                recall_score=c.get("recall_score", c["score"]),
                recall_type=c[channel],
            )
            for c in candidates
        ]
        return result

    async def _rank(self, user, candidates, cfg):
        limit = cfg.ranking_top_k
        if not cfg.enable_ranking:
            return candidates[:limit], "recall_only"
        service = self.ranking_service
        try:
            ranked = await service.rank(user, candidates, limit, cfg.ranking_strategy)
        except RankerNotDeployed:
            if cfg.ranking_strategy is not None:
                raise
            return candidates[:limit], "fallback"
        return ranked, cfg.ranking_strategy or service.active_strategy

    def get_health_status(self):
        cold = self.cold_start_service
        ranker = self.ranking_service
        return {
            "cold_start": {
                "available": True,
                "ready": es_service.is_available(),
                "strategies": cold.strategy_names,
                "threshold": PipelineConfig.cold_start_threshold,
            },
            "recall": {
                "available": True,
                "vector_model_deployed": self.retrieval_service.index.path.is_file(),
                "strategies": len(self.retrieval_service.strategies),
            },
            "ranking": {
                "available": True,
                "ready": ranker.is_ready,
                "strategy": ranker.active_strategy,
            },
            "reranking": {
                "available": True,
                "ready": True,
                "strategies": ["genre_dispersion", "decade_dispersion"],
            },
        }


@lru_cache(maxsize=1)
def _pipeline(directory):
    return RecommendationPipeline(directory)


def get_pipeline() -> RecommendationPipeline:
    return _pipeline(config.live_dir())
