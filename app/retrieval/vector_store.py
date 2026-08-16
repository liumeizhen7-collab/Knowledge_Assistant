from functools import cache

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import (
    QdrantVectorStore as LlamaIndexQdrantVectorStore,
)
from qdrant_client import QdrantClient, models

from app.config import get_config
from app.llm.openai_client import get_embedding_model
from app.schemas import ChunkedPDF, IngestResult


def index_chunks(
    store: "QdrantVectorStore",
    chunked_pdfs: list[ChunkedPDF],
) -> list[IngestResult]:
    nodes = [node for pdf in chunked_pdfs for node in pdf.nodes]
    store.index.insert_nodes(nodes)
    return [
        IngestResult(
            document_id=pdf.document_id,
            filename=pdf.filename,
            page_count=pdf.page_count,
            chunk_count=len(pdf.nodes),
        )
        for pdf in chunked_pdfs
    ]


class QdrantVectorStore:
    """Embedded Qdrant-backed hybrid vector index."""

    def __init__(self) -> None:
        config = get_config()
        self.collection = config.qdrant_collection
        self.vector_size = config.embedding_dimensions
        config.qdrant_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(config.qdrant_path))
        self.embedding_model: OpenAIEmbedding = get_embedding_model()
        self._validate_collection()
        self.vector_store = LlamaIndexQdrantVectorStore(
            client=self.client,
            collection_name=self.collection,
            enable_hybrid=True,
            fastembed_sparse_model=config.sparse_model,
            index_doc_id=False,
            dense_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        self.index = VectorStoreIndex.from_vector_store(
            self.vector_store,
            embed_model=self.embedding_model,
        )

    def close(self) -> None:
        self.client.close()

    def _validate_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            return

        params = self.client.get_collection(self.collection).config.params
        dense = params.vectors
        sparse = params.sparse_vectors or {}
        dense_config = dense.get("text-dense") if isinstance(dense, dict) else None
        if (
            dense_config is None
            or dense_config.size != self.vector_size
            or "text-sparse-new" not in sparse
        ):
            raise ValueError(
                f"Qdrant collection '{self.collection}' is not compatible with "
                "LlamaIndex hybrid search. Use a new QDRANT_COLLECTION name."
            )


@cache
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore()
