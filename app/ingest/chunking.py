from uuid import uuid4

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from app.config import get_config
from app.schemas import ChunkedPDF, ParsedPage, ParsedPDF


def make_splitter() -> SentenceSplitter:
    config = get_config()
    return SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )


def chunk_pdfs(
    parsed_pdfs: list[ParsedPDF],
    splitter: SentenceSplitter,
) -> list[ChunkedPDF]:
    return [
        ChunkedPDF(
            document_id=pdf.document_id,
            filename=pdf.filename,
            page_count=len(pdf.pages),
            nodes=chunk_pages(
                pdf.pages,
                splitter,
                pdf.document_id,
                pdf.filename,
            ),
        )
        for pdf in parsed_pdfs
    ]


def chunk_pages(
    pages: list[ParsedPage],
    splitter: SentenceSplitter,
    document_id: str,
    filename: str,
) -> list[TextNode]:
    nodes = []
    excluded_metadata = ["document_id", "filename", "page_number"]
    for page in pages:
        for text in splitter.split_text(page.text):
            if cleaned := text.strip():
                nodes.append(
                    TextNode(
                        id_=str(uuid4()),
                        text=cleaned,
                        metadata={
                            "document_id": document_id,
                            "filename": filename,
                            "page_number": page.page_number,
                        },
                        excluded_embed_metadata_keys=excluded_metadata,
                        excluded_llm_metadata_keys=excluded_metadata,
                    )
                )
    if not nodes:
        raise ValueError("The PDF did not produce any searchable chunks.")
    return nodes
