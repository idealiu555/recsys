"""Route requests through cold start or retrieval, then share enrichment and reranking."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from online.cold_start import get_cold_start_service
from online.ranking import RankerNotDeployed, RankingService
from online.reranking import get_reranking_service
from online.retrieval import RetrievalService

ItemFeaturesProvider = Callable[[list[int]], Awaitable[dict[int, dict[str, Any]]]]


@dataclass
class PipelineConfig:
    recall_top_k: int = 100
    ranking_top_k: int = 20
    ranking_strategy: str | None = None
    enable_ranking: bool = True
    enable_reranking: bool = True
    enable_cold_start: bool = True
    cold_start_threshold: int = 5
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
    def __init__(self):
        self.retrieval_service = RetrievalService()
        self.ranking_service = RankingService()
        self.reranking_service = get_reranking_service()
        self.cold_start_service = get_cold_start_service()

    async def recommend(
        self,
        user_features: dict[str, Any],
        item_features_provider: ItemFeaturesProvider | None = None,
        config: PipelineConfig | None = None,
    ) -> RecommendationResult:
        cfg = config or PipelineConfig()
        user, seen = await self.retrieval_service.user_context(user_features)
        cold = (
            cfg.enable_cold_start
            and self.cold_start_service.is_ready
            and len(seen) < cfg.cold_start_threshold
        )
        if cold:
            # Cold-start strategies use history only to exclude watched movies.
            user["hist_movie_ids"] = sorted(seen)
            candidates = await self.cold_start_service.recommend(user, top_k=cfg.cold_start_top_k)
        else:
            candidates = await self.retrieval_service.retrieve(user, seen, cfg.recall_top_k)

        result = RecommendationResult(
            recall_count=len(candidates),
            ranking_strategy="cold_start" if cold else "none",
            is_cold_start=cold,
        )
        if candidates and item_features_provider:
            features = await item_features_provider([c["movie_id"] for c in candidates])
            # Drop stale index entries before top-k so they cannot displace live movies.
            candidates = [
                {**c, **features[c["movie_id"]]} for c in candidates if c["movie_id"] in features
            ]

        if not candidates:
            return result

        if not cold:
            candidates, result.ranking_strategy = await self._rank(user, candidates, cfg)

        reranker = self.reranking_service
        if cfg.enable_reranking and reranker and reranker.enabled:
            candidates = await reranker.rerank(items=candidates, user_features=user)
            result.reranking_strategies = reranker.strategy_names

        result.items = [
            RecommendationItem(
                movie_id=c["movie_id"],
                score=c["score"],
                recall_score=c.get("recall_score", c["score"]),
                recall_type=c["cold_start_type"] if cold else c["recall_type"],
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
        reranker = self.reranking_service
        return {
            "cold_start": {
                "available": True,
                "ready": cold.is_ready,
                "strategies": cold.strategy_names,
                "threshold": cold.detector.threshold,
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
                "available": reranker is not None,
                "ready": reranker is not None and reranker.is_ready,
                "strategies": reranker.strategy_names if reranker else [],
            },
        }


@cache
def get_pipeline() -> RecommendationPipeline:
    return RecommendationPipeline()
