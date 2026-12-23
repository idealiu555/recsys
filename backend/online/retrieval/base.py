from abc import ABC, abstractmethod
from typing import Any


class RetrievalStrategy(ABC):
    @abstractmethod
    async def retrieve(self, user_context: dict[str, Any], k: int) -> list[dict[str, Any]]:
        """Return up to k candidates with movie_id, score and recall_type."""
