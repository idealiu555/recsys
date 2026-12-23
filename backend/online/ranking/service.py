"""Select a ranker per request without mutating global model selection."""

import asyncio
from functools import cache

import torch

from online.checkpoints import Checkpoint
from recsys import config
from recsys.features import online_batch
from recsys.models import RANKERS


class RankingService:
    def __init__(self):
        self.models = {name: Checkpoint(name) for name in RANKERS}
        self.active_strategy = config.DEFAULT_RANKER
        if self.active_strategy not in self.models:
            raise ValueError(f"Unknown RANKING_MODEL: {self.active_strategy}")

    @property
    def is_ready(self):
        return self.models[self.active_strategy].path.is_file()

    @torch.inference_mode()
    def _score(self, name, user, candidates, top_k):
        predictor = self.models[name].get()
        batch = online_batch(predictor.schema, user, candidates)
        scores = predictor.model(batch).sigmoid()
        if scores.shape != (len(candidates),) or not torch.isfinite(scores).all():
            raise ValueError(f"{name} returned invalid scores")
        values, positions = scores.topk(min(top_k, len(candidates)))
        return [
            {**candidates[i], "recall_score": candidates[i].get("score", 0.0), "score": value}
            for i, value in zip(positions.tolist(), values.tolist())
        ]

    async def rank(self, user_features, candidates, top_k=None, strategy=None):
        name = self.active_strategy if strategy is None else strategy
        if name not in self.models:
            raise ValueError(f"Unknown ranking strategy: {name}")
        if not candidates:
            return []
        limit = len(candidates) if top_k is None else top_k
        return await asyncio.to_thread(self._score, name, user_features, candidates, limit)


@cache
def get_ranking_service():
    return RankingService()
