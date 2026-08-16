from functools import cache

from llama_index.core.schema import MetadataMode
from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQueryMode,
)

from app.config import get_config
from app.ingest.normalize import keep_best_by, normalize_text, unique_by
from app.observability.tracing import trace_step
from app.retrieval.vector_store import QdrantVectorStore, get_vector_store
from app.schemas import RetrievedChunk


class RetrievalService:
    """Dense+sparse hybrid retrieval."""

    def __init__(self) -> None:
        config = get_config()
        self.similarity_top_k = config.similarity_top_k
        self.sparse_top_k = config.sparse_top_k
        self.hybrid_top_k = max(self.similarity_top_k, self.sparse_top_k)
        self.alpha = config.hybrid_alpha
        self.store: QdrantVectorStore = get_vector_store()

    @trace_step(
        name="Retrieve chunks",
        kind="RETRIEVER",
        attributes={"app.component": "qdrant"},
    )
    def retrieve(
        self,
        document_ids: list[str],
        query: str,
    ) -> list[RetrievedChunk]:
        document_ids = unique_by(document_ids, key=lambda value: value)
        if not document_ids:
            raise ValueError("At least one document ID is required.")

        retriever = self._retriever(document_ids)
        chunks = [
            RetrievedChunk(
                text=item.node.get_content(metadata_mode=MetadataMode.NONE),
                filename=str(item.node.metadata.get("filename", "unknown.pdf")),
                page_number=int(item.node.metadata.get("page_number", 0)),
                score=float(item.score or 0),
            )
            for item in retriever.retrieve(query)
        ]
        return dedupe_chunks(chunks)

    def _retriever(self, document_ids: list[str]):
        return self.store.index.as_retriever(
            vector_store_query_mode=VectorStoreQueryMode.HYBRID,
            similarity_top_k=self.similarity_top_k,
            sparse_top_k=self.sparse_top_k,
            hybrid_top_k=self.hybrid_top_k,
            alpha=self.alpha,
            filters=MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="document_id",
                        value=document_ids,
                        operator=FilterOperator.IN,
                    )
                ]
            ),
        )


@cache
def get_retrieval_service() -> RetrievalService:
    return RetrievalService()


def dedupe_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return keep_best_by(
        chunks,
        key=lambda chunk: (
            chunk.filename,
            chunk.page_number,
            normalize_text(chunk.text),
        ),
        score=lambda chunk: chunk.score,
    )
