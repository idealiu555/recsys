"""The two vector channels share the exact same normalized item table."""

import asyncio

import torch

from online.checkpoints import Checkpoint
from recsys.features import online_batch

from .base import RetrievalStrategy


class VectorIndex:
    @torch.inference_mode()
    def __init__(self, predictor):
        self.predictor = predictor
        vocab = predictor.schema["vocab"]["movie_id"]
        known = [
            mid for mid in sorted(vocab, key=vocab.get) if predictor.schema["items"][vocab[mid]][0]
        ]
        self.ids = list(map(int, known))
        self.positions = {mid: i for i, mid in enumerate(self.ids)}
        self.vectors = predictor.model.items(
            torch.tensor([vocab[mid] for mid in known], dtype=torch.long)
        )

    @torch.inference_mode()
    def search(self, user, k, channel):
        if channel == "youtube_dnn":
            query = self.predictor.model(online_batch(self.predictor.schema, user))[0]
            scores = self.vectors @ query
        else:
            history = user.get("hist_movie_ids")
            if not history:
                return []
            pos = next((self.positions[m] for m in reversed(history) if m in self.positions), None)
            if pos is None:
                return []
            scores = self.vectors @ self.vectors[pos]
            scores[pos] = -torch.inf
            k = min(k, len(self.ids) - 1)
        values, indices = scores.topk(min(k, len(self.ids)))
        return [
            {"movie_id": self.ids[i], "score": s, "recall_type": channel}
            for i, s in zip(indices.tolist(), values.tolist())
        ]


class VectorRetrieval(RetrievalStrategy):
    def __init__(self, index: Checkpoint, channel: str):
        self.index = index
        self.channel = channel

    async def retrieve(self, user_context, k):
        return await asyncio.to_thread(self._search, user_context, k)

    def _search(self, user, k):
        return self.index.get().search(user, k, self.channel)
