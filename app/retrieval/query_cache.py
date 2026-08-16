from functools import cache
import hashlib
import json
import logging

from redisvl.extensions.cache.llm import SemanticCache as RedisSemanticCache
from redisvl.query.filter import Tag
from redisvl.utils.vectorize.base import BaseVectorizer

from app.config import get_config
from app.llm.openai_client import get_embedding_model
from app.schemas import RetrievedChunk


logger = logging.getLogger(__name__)


class QueryCache:
    """RedisVL semantic cache for decomposed retrieval queries."""

    def __init__(self) -> None:
        config = get_config()
        self.enabled = config.semantic_cache_enabled
        self.cache = None

        if self.enabled:
            try:
                self.cache = RedisSemanticCache(
                    name=f"{config.semantic_cache_namespace}:retrieval",
                    redis_url=config.redis_url,
                    distance_threshold=1 - config.semantic_cache_threshold,
                    vectorizer=BaseVectorizer(
                        model=config.embedding_model,
                        dims=config.embedding_dimensions,
                    ),
                    filterable_fields=[{"name": "scope", "type": "tag"}],
                )
            except Exception as exc:
                logger.warning("Query cache disabled: %s", exc)
                self.enabled = False

    def get(self, document_ids: list[str], query: str) -> list[RetrievedChunk] | None:
        if not self.enabled or self.cache is None:
            return None

        try:
            results = self.cache.check(
                vector=get_embedding_model().get_text_embedding(query),
                filter_expression=Tag("scope") == self._scope(document_ids),
                return_fields=["response"],
            )
        except Exception as exc:
            logger.warning("Query cache read failed: %s", exc)
            return None

        if not results:
            return None

        try:
            sources = [
                RetrievedChunk(**source)
                for source in json.loads(results[0]["response"])
            ]
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Query cache payload ignored: %s", exc)
            return None

        logger.info("Query cache hit: query=%s", query)
        return sources

    def set(
        self,
        document_ids: list[str],
        query: str,
        sources: list[RetrievedChunk],
    ) -> None:
        if not self.enabled or self.cache is None or not sources:
            return

        try:
            self.cache.store(
                prompt=query,
                response=json.dumps([source.model_dump() for source in sources]),
                vector=get_embedding_model().get_text_embedding(query),
                filters={"scope": self._scope(document_ids)},
            )
        except Exception as exc:
            logger.warning("Query cache write failed: %s", exc)

    def _scope(self, document_ids: list[str]) -> str:
        return hashlib.sha256("|".join(sorted(document_ids)).encode()).hexdigest()


@cache
def get_query_cache() -> QueryCache:
    return QueryCache()
