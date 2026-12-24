"""Report failed probes even when a client returns False without raising."""

from typing import Annotated

from fastapi import APIRouter, Depends
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.config import settings
from app.schemas import HealthCheck
from app.services.elasticsearch_service import es_service

router = APIRouter()


@router.get("/health", response_model=HealthCheck, tags=["health"])
def health_check(db: Annotated[Session, Depends(get_db)]):
    try:
        db.execute(text("SELECT 1"))
        database = True
    except SQLAlchemyError:
        database = False
    try:
        with Redis.from_url(settings.redis_url) as client:
            cache = client.ping()
    except RedisError:
        cache = False
    statuses = {"database": database, "redis": cache, "elasticsearch": es_service.is_available()}
    return HealthCheck(
        status="healthy" if all(statuses.values()) else "degraded",
        version=settings.app_version,
        **{key: "healthy" if ok else "unhealthy" for key, ok in statuses.items()},
    )
