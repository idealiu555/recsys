"""Select a ranker per request without mutating global model selection."""

import asyncio

import torch

from online.checkpoints import Checkpoint
from recsys import config
from recsys.features import online_batch
from recsys.models.registry import RANKERS


class RankerNotDeployed(FileNotFoundError):
    """A registered ranker has no published checkpoint."""


class RankingService:
    def __init__(self, directory=None):
        self.models = {name: Checkpoint(name, directory=directory) for name in RANKERS}
        self.active_strategy = config.DEFAULT_RANKER
        if self.active_strategy not in self.models:
            raise ValueError(f"Unknown RANKING_MODEL: {self.active_strategy}")

    @property
    def is_ready(self):
        return self.models[self.active_strategy].path.is_file()

    @torch.inference_mode()
    def _score(self, name, user, candidates, top_k):
        try:
            predictor = self.models[name].get()
        except FileNotFoundError as exc:
            raise RankerNotDeployed(name) from exc
        batch = online_batch(predictor.schema, user, candidates)
        logits = predictor.model(batch)
        if logits.shape != (len(candidates),) or not torch.isfinite(logits).all():
            raise ValueError(f"{name} returned invalid scores")
        values, positions = logits.topk(min(top_k, len(candidates)))
        return [
            {**candidates[i], "recall_score": candidates[i].get("score", 0.0), "score": value}
            for i, value in zip(positions.tolist(), values.sigmoid().tolist())
        ]

    async def rank(self, user_features, candidates, top_k=None, strategy=None):
        name = self.active_strategy if strategy is None else strategy
        if name not in self.models:
            raise ValueError(f"Unknown ranking strategy: {name}")
        if not candidates:
            return []
        limit = len(candidates) if top_k is None else top_k
        return await asyncio.to_thread(self._score, name, user_features, candidates, limit)
