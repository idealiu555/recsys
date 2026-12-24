"""Elasticsearch 电影搜索服务"""

import copy
import logging
from typing import ClassVar

from elasticsearch import ApiError, Elasticsearch, TransportError
from elasticsearch.helpers import bulk

from app.config import settings
from app.dataset import get_profile

logger = logging.getLogger(__name__)


class ElasticsearchService:
    """Elasticsearch 操作服务"""

    INDEX_NAME = "movies"

    # 电影索引映射配置
    INDEX_MAPPING: ClassVar[dict] = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "movie_analyzer": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding"],
                    }
                }
            },
        },
        "mappings": {
            "properties": {
                "movie_id": {"type": "integer"},
                "title": {
                    "type": "text",
                    "analyzer": "movie_analyzer",
                    "fields": {"keyword": {"type": "keyword"}, "suggest": {"type": "completion"}},
                },
                "year": {"type": "integer"},
                "genres": {
                    "type": "text",
                    "analyzer": "movie_analyzer",
                    # 召回与冷启动的查询按 genres.keyword 过滤
                    "fields": {"keyword": {"type": "keyword"}},
                },
                "description": {"type": "text", "analyzer": "movie_analyzer"},
                "imdb_id": {"type": "keyword"},
                "avg_rating": {"type": "float"},
                "imdb_rating": {"type": "float"},
                "rating_count": {"type": "integer"},
                "imdb_votes": {"type": "integer"},
                "runtime_minutes": {"type": "integer"},
                "title_type": {"type": "keyword"},
            }
        },
    }

    @staticmethod
    def _use_cjk() -> bool:
        """数据集设定为中文分词时，索引用内置 cjk 分析器（相邻两字切分），匹配要求全部词项命中"""
        return get_profile()["search_analyzer"] == "cjk"

    def _index_body(self) -> dict:
        """按数据集设定生成索引配置"""
        body = copy.deepcopy(self.INDEX_MAPPING)
        if self._use_cjk():
            body["settings"]["analysis"]["analyzer"]["movie_analyzer"] = {"type": "cjk"}
        return body

    def __init__(self):
        """初始化 Elasticsearch 客户端"""
        try:
            self.client = Elasticsearch(
                [settings.elasticsearch_url],
                verify_certs=False,
                max_retries=3,
                retry_on_timeout=True,
            )
        except ValueError as e:
            logger.error(f"✗ Elasticsearch 连接错误: {e}")
            self.client = None

    def is_available(self) -> bool:
        """检查 Elasticsearch 是否可用"""
        if not self.client:
            return False
        try:
            return self.client.ping()
        except (ApiError, TransportError):
            return False

    def create_index(self, delete_existing: bool = False) -> bool:
        """使用正确的映射创建电影索引"""
        if self.client is None:
            logger.warning("Elasticsearch 不可用，跳过索引创建")
            return False

        try:
            # 如果请求，删除已存在的索引
            if delete_existing and self.client.indices.exists(index=self.INDEX_NAME):
                self.client.indices.delete(index=self.INDEX_NAME)
                logger.info(f"已删除现有索引: {self.INDEX_NAME}")

            # 如果索引不存在则创建
            if not self.client.indices.exists(index=self.INDEX_NAME):
                self.client.indices.create(index=self.INDEX_NAME, body=self._index_body())
                logger.info(f"✓ 已创建索引: {self.INDEX_NAME}")
            return True
        except (ApiError, TransportError) as e:
            logger.error(f"✗ 创建索引错误: {e}")
            return False

    def bulk_index_movies(self, movies, batch_size=1000) -> bool:
        """Stream mapped movie fields and propagate partial failures to the importer."""
        if self.client is None:
            return False
        fields = self.INDEX_MAPPING["mappings"]["properties"]
        actions = (
            {
                "_index": self.INDEX_NAME,
                "_id": movie.movie_id,
                "_source": {field: getattr(movie, field) for field in fields},
            }
            for movie in movies
        )
        try:
            success, failed = bulk(
                self.client, actions, chunk_size=batch_size, stats_only=True, raise_on_error=False
            )
        except (ApiError, TransportError) as exc:
            logger.error("电影索引失败: %s", exc)
            return False
        if failed:
            logger.error("索引成功 %d 部，失败 %d 部", success, failed)
        return failed == 0

    def search_movies(self, query: str, limit: int = 20, min_score: float = 0.1) -> list[dict]:
        """
        多字段搜索电影

        Args:
            query: 搜索查询字符串
            limit: 最大结果数量
            min_score: 最小相关性分数

        Returns:
            带分数的电影字典列表
        """
        if self.client is None:
            logger.warning("Elasticsearch 不可用")
            return []

        if not query or not query.strip():
            return []

        try:
            operator = "and" if self._use_cjk() else "or"

            # 带权重提升的多字段搜索
            search_query = {
                "bool": {
                    "should": [
                        # 精确标题匹配（最高优先级）
                        {"match_phrase": {"title": {"query": query, "boost": 10.0}}},
                        # 标题前缀匹配（高优先级）
                        {"match_phrase_prefix": {"title": {"query": query, "boost": 5.0}}},
                        # 标题模糊匹配（中优先级）
                        {
                            "match": {
                                "title": {
                                    "query": query,
                                    "operator": operator,
                                    "fuzziness": "AUTO",
                                    "boost": 3.0,
                                }
                            }
                        },
                        # 类型匹配（中优先级）
                        {"match": {"genres": {"query": query, "boost": 2.0}}},
                        # 简介匹配（低优先级）
                        {
                            "match": {
                                "description": {
                                    "query": query,
                                    "operator": operator,
                                    "fuzziness": "AUTO",
                                    "boost": 1.0,
                                }
                            }
                        },
                    ],
                    "minimum_should_match": 1,
                }
            }

            response = self.client.search(
                index=self.INDEX_NAME,
                query=search_query,
                size=limit,
                min_score=min_score,
                _source=True,
            )

            results = []
            for hit in response["hits"]["hits"]:
                movie = hit["_source"]
                movie["score"] = hit["_score"]
                results.append(movie)

            logger.info(f"搜索 '{query}' 返回 {len(results)} 条结果")
            return results
        except (ApiError, TransportError) as e:
            logger.error(f"✗ 搜索查询 '{query}' 错误: {e}")
            return []

    def update_movie(self, movie_id: int, movie_data: dict) -> bool:
        """更新索引中的电影"""
        if self.client is None:
            return False

        try:
            # Rating refreshes serialize per movie. Bound the wait while the row is locked.
            client = self.client.options(request_timeout=1, max_retries=0)
            client.update(index=self.INDEX_NAME, id=movie_id, doc=movie_data)
            logger.debug(f"已更新索引中的电影: {movie_id}")
            return True
        except (ApiError, TransportError) as e:
            logger.error(f"✗ 更新电影 {movie_id} 错误: {e}")
            return False


# 全局实例
es_service = ElasticsearchService()
