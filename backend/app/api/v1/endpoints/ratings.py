"""Rating mutations share one transaction and refresh derived state after commit."""

import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.auth import get_current_user
from app.models import Movie, Rating, User
from app.schemas import RatingCreate, RatingResponse
from app.services.elasticsearch_service import es_service
from app.services.feedback import refresh_profile

router = APIRouter(tags=["ratings"])


class UserRatingResponse(BaseModel):
    rating: int | None
    has_rated: bool


def change_rating(db, uid, mid, score):
    movie = db.get(Movie, mid, with_for_update=True)
    if movie is None:
        raise HTTPException(404, "电影不存在")
    rating = db.get(Rating, (uid, mid))
    result = None
    if score is None:
        if rating is None:
            raise HTTPException(404, "评分不存在")
        db.delete(rating)
    else:
        if rating is None:
            rating = Rating(user_id=uid, movie_id=mid)
            db.add(rating)
        rating.rating = score
        rating.timestamp = int(time.time())
        result = RatingResponse(user_id=uid, movie_id=mid, rating=score, timestamp=rating.timestamp)
    db.flush()
    avg, count = db.execute(
        select(func.avg(Rating.rating), func.count()).where(Rating.movie_id == mid)
    ).one()
    movie.avg_rating = float(avg) if avg is not None else None
    movie.rating_count = count
    db.commit()

    refresh_profile(db, uid)
    # A slower update must not overwrite a later rating. Reload after locking the movie.
    with db.begin():
        db.refresh(movie, ["avg_rating", "rating_count"], with_for_update=True)
        es_service.update_movie(
            mid, {"avg_rating": movie.avg_rating, "rating_count": movie.rating_count}
        )
    return result


@router.post("/ratings", response_model=RatingResponse, status_code=201)
def create_or_update_rating(
    rating_data: RatingCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    return change_rating(db, current_user.user_id, rating_data.movie_id, rating_data.rating)


@router.get("/ratings/movie/{movie_id}", response_model=UserRatingResponse)
def get_user_rating(
    movie_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    row = db.get(Rating, (current_user.user_id, movie_id))
    return UserRatingResponse(rating=row.rating if row else None, has_rated=row is not None)


@router.delete("/ratings/movie/{movie_id}", status_code=204)
def delete_rating(
    movie_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    change_rating(db, current_user.user_id, movie_id, None)
