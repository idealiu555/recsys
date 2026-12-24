"""User profiles and recent ratings."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_db
from app.core.auth import get_current_user
from app.models import Rating, User
from app.schemas import RecentRating, UserProfile, UserUpdate
from app.services.feedback import refresh_profile
from recsys.history import RECENT, preferences

router = APIRouter(tags=["users"])


@router.get("/users/me", response_model=UserProfile)
def get_current_user_profile(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    rows = db.scalars(
        select(Rating)
        .options(joinedload(Rating.movie))
        .where(Rating.user_id == current_user.user_id)
        .order_by(Rating.timestamp.desc(), Rating.movie_id.desc())
        .limit(RECENT)
    )
    profile = UserProfile.model_validate(current_user)
    profile.recent_ratings = [
        RecentRating(
            movie_id=r.movie_id,
            title=r.movie.title,
            genres=r.movie.genres or [],
            rating=r.rating,
            timestamp=r.timestamp,
        )
        for r in rows
    ]
    profile.frequent_genres = preferences((r.rating, r.genres) for r in profile.recent_ratings)[
        "frequent_genres"
    ]
    return profile


@router.put("/users/me", response_model=UserProfile)
def update_user_profile(
    user_update: UserUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    for field, value in user_update.model_dump(exclude_unset=True).items():
        setattr(current_user, field, value)
    if current_user.preferred_genres is None:
        current_user.preferred_genres = []
    uid = current_user.user_id
    db.commit()
    refresh_profile(db, uid)
    return get_current_user_profile(current_user, db)
