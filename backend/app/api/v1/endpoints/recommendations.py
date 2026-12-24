"""Movie recommendation API."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.config import settings
from app.core.auth import optional_user
from app.models import Movie, User
from app.services.feedback import rating_history
from online.pipeline import PipelineConfig, get_pipeline
from online.ranking import RankerNotDeployed
from recsys.models.registry import RANKERS

router = APIRouter()


class UserFeaturesRequest(BaseModel):
    """推荐请求的用户特征"""

    user_id: int | None = None
    gender: str | None = None
    age: int | str | None = None
    occupation: str | None = None
    zip_code: str | None = None
    hist_movie_ids: list[int] = Field(default_factory=list)
    preferred_genres: list[str] = Field(default_factory=list)


class RecommendationItemResponse(BaseModel):
    """响应中的单个推荐项"""

    movie_id: int
    title: str
    genres: list[str]
    score: float = Field(..., description="排序分数")
    recall_score: float | None = None
    recall_type: str | None = None
    poster_url: str | None = None


class RecommendationResponse(BaseModel):
    """推荐 API 响应"""

    items: list[RecommendationItemResponse]
    recall_count: int
    ranking_strategy: str


def enrich_user_features(features: UserFeaturesRequest, db: Session, viewer: User | None) -> dict:
    user = features.model_dump()
    fresh = (
        select(Movie.movie_id)
        .where(Movie.created_by.is_not(None), Movie.rating_count == 0)
        .order_by(Movie.movie_id.desc())
        .limit(10)
    )
    user["fresh_movie_ids"] = list(db.scalars(fresh))
    if viewer is None:
        return user
    user["user_id"] = viewer.user_id
    history = rating_history(db, viewer.user_id)
    user.update(history)
    if features.hist_movie_ids:
        user["hist_movie_ids"] = features.hist_movie_ids
    user["seen_movie_ids"] = history["hist_movie_ids"]
    for field in ("gender", "age", "occupation", "zip_code", "preferred_genres"):
        if user[field] is None or field not in features.model_fields_set:
            user[field] = getattr(viewer, field)
    return user


def load_movies(db: Session, ids: list[int]) -> dict:
    rows = (
        db.query(Movie.movie_id, Movie.title, Movie.genres, Movie.is_adult, Movie.year)
        .filter(Movie.movie_id.in_(ids))
        .all()
    )
    return {row.movie_id: row for row in rows}


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend(
    features: UserFeaturesRequest,
    db: Annotated[Session, Depends(get_db)],
    viewer: Annotated[User | None, Depends(optional_user)],
    recall_k: int = Query(default=100, ge=10, le=500, description="Recall candidates"),
    ranking_model: str | None = Query(None, description=f"Ranker override ({', '.join(RANKERS)})"),
    top_k: int = Query(default=20, ge=1, le=100, description="Final results"),
):
    """Return personalized movies with the strategy actually used."""
    if ranking_model is not None and ranking_model not in RANKERS:
        raise HTTPException(422, detail=f"可选精排模型: {', '.join(RANKERS)}")

    if features.user_id is not None:
        if viewer is None:
            raise HTTPException(401, "指定用户需要登录")
        if features.user_id != viewer.user_id:
            raise HTTPException(403, "不能请求其他用户的推荐")
    user = await asyncio.to_thread(enrich_user_features, features, db, viewer)
    movies = {}

    async def item_features_provider(ids):
        movies.update(await asyncio.to_thread(load_movies, db, ids))
        return {
            mid: {"genres": m.genres or [], "isAdult": m.is_adult, "year": m.year}
            for mid, m in movies.items()
        }

    try:
        result = await get_pipeline().recommend(
            user_features=user,
            item_features_provider=item_features_provider,
            config=PipelineConfig(
                recall_top_k=recall_k,
                ranking_top_k=top_k,
                cold_start_top_k=top_k,
                ranking_strategy=ranking_model,
            ),
        )
    except RankerNotDeployed as exc:
        raise HTTPException(503, detail="请求的精排模型尚未部署") from exc

    items = [
        RecommendationItemResponse(
            movie_id=item.movie_id,
            title=movies[item.movie_id].title,
            genres=movies[item.movie_id].genres or [],
            score=item.score,
            recall_score=item.recall_score,
            recall_type=item.recall_type,
            poster_url=f"{settings.api_prefix}/posters/{item.movie_id}.png",
        )
        for item in result.items
    ]
    return RecommendationResponse(
        items=items, recall_count=result.recall_count, ranking_strategy=result.ranking_strategy
    )


@router.get("/health")
def health():
    return get_pipeline().get_health_status()
