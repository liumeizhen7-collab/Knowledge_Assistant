from llama_index.core.schema import TextNode
from pydantic import BaseModel, ConfigDict, Field


class ImmutableModel(BaseModel):
    """Base model for internal values that must not change after creation."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)


class ParsedPage(ImmutableModel):
    """Text extracted from one PDF page."""

    page_number: int
    text: str


class UploadedPDF(ImmutableModel):
    """PDF content loaded from an uploaded file."""

    content: bytes
    filename: str


class ParsedPDF(ImmutableModel):
    """A PDF after text extraction."""

    document_id: str
    filename: str
    pages: list[ParsedPage]


class ChunkedPDF(ImmutableModel):
    """A PDF after chunking into indexable nodes."""

    document_id: str
    filename: str
    page_count: int
    nodes: list[TextNode]


class RetrievedChunk(ImmutableModel):
    """A retrieved text segment with its current relevance score."""

    text: str
    filename: str
    page_number: int
    score: float


class IngestResult(ImmutableModel):
    """Summary returned after a PDF has been indexed."""

    document_id: str
    filename: str
    page_count: int
    chunk_count: int


class AnswerResult(ImmutableModel):
    """Generated answer and the source chunks used to support it."""

    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
