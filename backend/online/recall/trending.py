"""Retrieve popular movies in the user's most frequent genres."""

import asyncio

from app.services.elasticsearch_service import es_service

from .base import RecallStrategy


class UserPreferenceRecallStrategy(RecallStrategy):
    async def recall(self, user_context, k):
        genres = user_context.get("frequent_genres")
        if not genres or es_service.client is None:
            return []
        response = await asyncio.to_thread(
            es_service.client.search,
            index=es_service.INDEX_NAME,
            query={
                "bool": {
                    "filter": [
                        {"terms": {"genres.keyword": genres}},
                        {"range": {"avg_rating": {"gte": 5}}},
                    ]
                }
            },
            sort=[{"rating_count": "desc"}, {"avg_rating": "desc"}],
            size=k,
            _source=["movie_id", "genres", "avg_rating"],
        )
        movies = (hit["_source"] for hit in response["hits"]["hits"])
        return [
            {
                "movie_id": int(item["movie_id"]),
                "genres": item.get("genres"),
                "score": float(item["avg_rating"]) / 10,
                "recall_type": "user_preference",
            }
            for item in movies
        ]
