"""电影"""

import json
import shutil
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.config import settings
from app.core.auth import get_current_admin_user
from app.dataset import get_profile
from app.models import Movie, NameBasics, TitleCrew, TitlePrincipal, User
from app.schemas import (
    CastMember,
    CrewMember,
    MovieCast,
    MovieCreate,
    MovieCrew,
    MovieDetail,
    MovieList,
    MovieListItem,
)
from app.services.elasticsearch_service import es_service

router = APIRouter()
DB = Annotated[Session, Depends(get_db)]

# 没有 IMDb 评分的数据集按站内评分排序时，评分数至少要有这么多（热门行更严）
MIN_RATING_COUNT = 20
POPULAR_MIN_RATING_COUNT = 100


@router.post("/movies", response_model=MovieDetail, status_code=201, tags=["movies"])
def create_movie(
    db: DB,
    current_admin: Annotated[User, Depends(get_current_admin_user)],
    movie_data: str = Form(..., description="电影数据，json格式"),
    poster: Annotated[UploadFile | None, File(description="海报图片，可选")] = None,
):
    """创建新电影（仅管理员）"""

    # 解析 JSON 字符串中的电影数据
    try:
        movie_create = MovieCreate.model_validate_json(movie_data)
    except ValidationError as exc:
        raise HTTPException(400, detail=exc.errors()[0]["msg"]) from exc

    # 检查 IMDb ID 是否已存在（如果提供了的话）
    if movie_create.imdb_id:
        existing = db.query(Movie).filter(Movie.imdb_id == movie_create.imdb_id).first()
        if existing:
            raise HTTPException(
                status_code=409,
                detail=f"电影 IMDb ID {movie_create.imdb_id} 已存在 (movie_id: {existing.movie_id})",
            )

    # 验证上传的海报
    if poster:
        # 检查文件大小
        max_size_bytes = settings.max_poster_size_mb * 1024 * 1024
        poster.file.seek(0, 2)  # 移动到文件末尾
        file_size = poster.file.tell()
        poster.file.seek(0)  # 移回文件开头

        if file_size > max_size_bytes:
            raise HTTPException(
                status_code=413, detail=f"海报文件太大。最大大小: {settings.max_poster_size_mb}MB"
            )

        # 检查文件类型
        if poster.content_type not in settings.allowed_poster_types:
            raise HTTPException(
                status_code=400,
                detail=f"海报文件类型无效。允许的类型: {', '.join(settings.allowed_poster_types)}",
            )

    # 创建电影记录
    new_movie = Movie(
        **movie_create.model_dump(),
        created_by=current_admin.user_id,
    )

    db.add(new_movie)
    db.commit()
    db.refresh(new_movie)

    es_service.bulk_index_movies([new_movie])

    # 保存海报（如果上传了）
    if poster:
        try:
            poster_dir = Path(settings.poster_dir)
            poster_dir.mkdir(parents=True, exist_ok=True)

            # 保存为 {movie_id}.png
            poster_path = poster_dir / f"{new_movie.movie_id}.png"

            with poster_path.open("wb") as buffer:
                shutil.copyfileobj(poster.file, buffer)

            print(f"✓ 海报已保存: {poster_path}")

        except OSError as e:
            print(f"⚠ 警告: 无法保存电影 {new_movie.movie_id} 的海报: {e}")
            # 不终止请求 - 电影已创建成功

    return new_movie


@router.get("/movies", response_model=MovieList, tags=["movies"])
def get_movies(
    db: DB,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    genre: str | None = Query(None, description="Filter by genre"),
    min_year: int | None = Query(None, description="Minimum release year"),
    max_year: int | None = Query(None, description="Maximum release year"),
    min_rating: float | None = Query(None, ge=0, le=10, description="Minimum rating"),
    sort_by: str = Query("rating", description="Sort by: rating, year, title"),
):
    """获取分页电影列表，支持过滤条件"""

    query = db.query(Movie)

    if genre:
        query = query.filter(Movie.genres.any(genre))

    if min_year:
        query = query.filter(Movie.year >= min_year)

    if max_year:
        query = query.filter(Movie.year <= max_year)

    has_imdb = get_profile()["imdb"]
    rating = Movie.imdb_rating if has_imdb else Movie.avg_rating
    if min_rating is not None:
        query = query.filter(rating >= min_rating)
    if sort_by == "rating" and not has_imdb:
        query = query.filter(Movie.rating_count >= MIN_RATING_COUNT)

    total = query.count()

    if sort_by == "rating":
        query = query.order_by(rating.desc().nullslast())
    elif sort_by == "year":
        query = query.order_by(Movie.year.desc().nullslast())
    elif sort_by == "title":
        query = query.order_by(Movie.title)

    offset = (page - 1) * page_size
    movies = query.order_by(Movie.movie_id).offset(offset).limit(page_size).all()

    return MovieList(
        items=movies,
        total=total,
        page=page,
        page_size=page_size,
        has_next=offset + page_size < total,
    )


@router.get("/movies/popular", response_model=list[MovieListItem], tags=["movies"])
def get_popular_movies(
    db: DB,
    limit: int = Query(20, ge=1, le=100, description="返回的电影数量"),
):
    """获取热门电影 - 基于 IMDb 评分和投票数；数据集没有 IMDb 评分时基于站内评分和评分数"""

    if get_profile()["imdb"]:
        movies = (
            db.query(Movie)
            .filter(Movie.imdb_votes >= 1000)
            .filter(Movie.imdb_rating.isnot(None))
            .order_by(Movie.imdb_rating.desc())
            .limit(limit)
            .all()
        )
    else:
        movies = (
            db.query(Movie)
            .filter(Movie.rating_count >= POPULAR_MIN_RATING_COUNT)
            .order_by(Movie.avg_rating.desc())
            .limit(limit)
            .all()
        )

    return movies


@router.get("/movies/{movie_id}", response_model=MovieDetail, tags=["movies"])
def get_movie(
    db: DB,
    movie_id: int,
):
    """获取指定电影的详细信息"""

    movie = db.query(Movie).filter(Movie.movie_id == movie_id).first()

    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found")

    return movie


@router.get("/movies/{movie_id}/cast", response_model=MovieCast, tags=["movies"])
def get_movie_cast(
    db: DB,
    movie_id: int,
    limit: int = Query(10, ge=1, le=50, description="返回的演员数量"),
):
    """获取指定电影的演员阵容"""

    movie = db.query(Movie).filter(Movie.movie_id == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail=f"电影 {movie_id} 不存在")
    if not movie.imdb_id:
        return MovieCast(movie_id=movie_id, movie_title=movie.title, cast=[])

    principals = (
        db.query(TitlePrincipal, NameBasics)
        .join(NameBasics, TitlePrincipal.nconst == NameBasics.nconst)
        .filter(TitlePrincipal.tconst == movie.imdb_id)
        .filter(TitlePrincipal.category.in_(["actor", "actress"]))
        .order_by(TitlePrincipal.ordering)
        .limit(limit)
        .all()
    )

    cast_list = []
    for principal, person in principals:
        character = None
        if principal.characters:
            try:
                char_list = json.loads(principal.characters)
                if isinstance(char_list, list) and len(char_list) > 0:
                    character = char_list[0]
                elif isinstance(char_list, str):
                    character = char_list
            except (json.JSONDecodeError, TypeError):
                character = principal.characters

        cast_list.append(
            CastMember(
                person_id=person.nconst,
                name=person.primary_name,
                character=character,
                category=principal.category,
                ordering=principal.ordering,
            )
        )

    return MovieCast(
        movie_id=movie_id,
        movie_title=movie.title,
        cast=cast_list,
    )


@router.get("/movies/{movie_id}/crew", response_model=MovieCrew, tags=["movies"])
def get_movie_crew(
    db: DB,
    movie_id: int,
):
    """获取指定电影的导演和编剧"""

    movie = db.query(Movie).filter(Movie.movie_id == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail=f"电影 {movie_id} 不存在")

    crew = None
    if movie.imdb_id:
        crew = db.query(TitleCrew).filter(TitleCrew.tconst == movie.imdb_id).first()

    if not crew:
        return MovieCrew(
            movie_id=movie_id,
            movie_title=movie.title,
            directors=[],
            writers=[],
        )

    directors = []
    if crew.directors:
        director_objs = db.query(NameBasics).filter(NameBasics.nconst.in_(crew.directors)).all()
        directors = [
            CrewMember(
                person_id=d.nconst,
                name=d.primary_name,
                birth_year=d.birth_year,
                death_year=d.death_year,
            )
            for d in director_objs
        ]

    writers = []
    if crew.writers:
        writer_objs = db.query(NameBasics).filter(NameBasics.nconst.in_(crew.writers)).all()
        writers = [
            CrewMember(
                person_id=w.nconst,
                name=w.primary_name,
                birth_year=w.birth_year,
                death_year=w.death_year,
            )
            for w in writer_objs
        ]

    return MovieCrew(
        movie_id=movie_id,
        movie_title=movie.title,
        directors=directors,
        writers=writers,
    )
