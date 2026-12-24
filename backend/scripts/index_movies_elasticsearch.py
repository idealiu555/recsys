"""从 PostgreSQL 流式构建 Elasticsearch 电影索引。"""

import argparse
import sys
from pathlib import Path

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database import SessionLocal
from app.models import Movie
from app.services.elasticsearch_service import es_service


def index_movies(recreate_index=False, batch_size=1000):
    query = select(Movie).order_by(Movie.movie_id).execution_options(yield_per=batch_size)
    with SessionLocal() as db:
        movies = db.scalars(query)
        if not es_service.create_index(delete_existing=recreate_index):
            return False
        return es_service.bulk_index_movies(movies, batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recreate-index", action="store_true", help="删除并重建索引")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正数")
    if not index_movies(args.recreate_index, args.batch_size):
        sys.exit("电影索引未全部完成，请检查错误日志。")
    print("电影索引完成。")


if __name__ == "__main__":
    main()
