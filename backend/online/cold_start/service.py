"""Cold-start sources share one ES query format and redistribute unused slots."""

import asyncio
import logging

from elasticsearch import ApiError, TransportError

from app.dataset import get_profile
from app.services.elasticsearch_service import es_service
from recsys.recall import (
    GENRE_COUNT,
    GENRE_RATING,
    POPULAR_COUNT,
    POPULAR_RATING,
    POPULAR_YEAR,
    merge,
    sources,
)

logger = logging.getLogger(__name__)


async def search(source, tags, k):
    if es_service.client is None:
        return []
    popular = source == "popular_recent"
    filters = [
        {"range": {"avg_rating": {"gte": POPULAR_RATING if popular else GENRE_RATING}}},
        {"range": {"rating_count": {"gte": POPULAR_COUNT if popular else GENRE_COUNT}}},
        {"range": {"year": {"gte": POPULAR_YEAR}}}
        if popular
        else {"terms": {"genres.keyword": tags}},
    ]
    try:
        response = await asyncio.to_thread(
            es_service.client.search,
            index=es_service.INDEX_NAME,
            query={"bool": {"filter": filters}},
            sort=[{"rating_count": "desc"}, {"avg_rating": "desc"}],
            size=k,
            _source=["movie_id", "avg_rating", "genres", "year"],
        )
    except (TransportError, ApiError) as exc:
        logger.warning("Cold-start source %s unavailable: %s", source, exc)
        return []
    return [
        {**doc, "score": doc["avg_rating"] / 10, "cold_start_type": source}
        for doc in (hit["_source"] for hit in response["hits"]["hits"])
    ]


class ColdStartService:
    strategy_names = ("ucb_genre", "preferred_genre", "popular_recent")

    async def recommend(self, user, top_k):
        seen = user.get("hist_movie_ids", [])
        channels = list(sources(user, get_profile()["genres"]))
        results = await asyncio.gather(
            *(search(name, tags, top_k + len(seen)) for name, _, tags in channels)
        )
        return merge(
            [(weight, items) for (_, weight, _), items in zip(channels, results)], seen, top_k
        )
