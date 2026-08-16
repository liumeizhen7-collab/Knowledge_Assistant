from functools import cache
from pathlib import Path

import gradio as gr

from app.config import get_config
from app.ingest.chunking import chunk_pdfs, make_splitter
from app.ingest.pdf import load_pdfs, parse_pdfs
from app.llm.openai_client import (
    OpenAIAgent,
    decompose_query,
    generate_answer,
    get_embedding_model,
    get_query,
    make_llm_agent,
)
from app.llm.prompts import render_prompts, render_query_expansion_prompt
from app.observability.tracing import shutdown_tracing
from app.retrieval.hybrid_retrieve import dedupe_chunks, get_retrieval_service
from app.retrieval.query_cache import get_query_cache
from app.retrieval.reranker import get_reranker_service
from app.retrieval.vector_store import get_vector_store, index_chunks
from app.schemas import AnswerResult, IngestResult, RetrievedChunk
from app.ui.gradio_app import CSS, build_ui


class PDFRAGWorkflow:
    def run(
        self,
        *,
        file_paths: list[Path] | None = None,
        document_ids: list[str] | None = None,
        question: str | None = None,
        top_k: int | None = None,
    ) -> list[IngestResult] | AnswerResult:
        if file_paths is not None:
            # Upload PDF -> parse text -> chunk -> embedding ingest.
            uploaded_pdfs = load_pdfs(file_paths)
            parsed_pdfs = parse_pdfs(uploaded_pdfs)
            chunks = chunk_pdfs(parsed_pdfs, make_splitter())
            return index_chunks(get_vector_store(), chunks)

        if not document_ids or not question:
            raise ValueError("Question answering needs document_ids and question.")

        config = get_config()

        # Get query -> decompose into smaller retrieval questions.
        query = get_query(question)
        sub_queries = decompose_query(
            _query_agent(), query, config.query_expansion_max_sub_questions
        )

        # Query cache -> retrieve only cache misses -> write misses back.
        sources: list[RetrievedChunk] = []
        query_cache = get_query_cache()
        retrieval = get_retrieval_service()
        for sub_query in sub_queries:
            cached_sources = query_cache.get(document_ids, sub_query)
            if cached_sources is not None:
                sources.extend(cached_sources)
                continue

            fresh_sources = retrieval.retrieve(document_ids, sub_query)
            query_cache.set(document_ids, sub_query, fresh_sources)
            sources.extend(fresh_sources)

        # Dedupe -> reranker -> answer.
        sources = dedupe_chunks(sources)
        sources = get_reranker_service().rerank(
            query, sources, top_k or config.rerank_top_k
        )
        return generate_answer(_answer_agent(), query, sources)

    def close(self) -> None:
        try:
            if _agent.cache_info().currsize:
                _agent().close()
            if get_vector_store.cache_info().currsize:
                get_vector_store().close()
            for cached in (
                _agent,
                _query_agent,
                _answer_agent,
                get_query_cache,
                get_retrieval_service,
                get_reranker_service,
                get_vector_store,
                get_embedding_model,
            ):
                cached.cache_clear()
        finally:
            shutdown_tracing()


def main() -> None:
    config = get_config()
    workflow = PDFRAGWorkflow()
    try:
        build_ui(workflow).launch(
            server_name=config.gradio_server_name,
            server_port=config.gradio_server_port,
            theme=gr.themes.Soft(),
            css=CSS,
            max_file_size=config.max_upload_mb * 1024 * 1024,
            auth=(
                (config.demo_auth_username, config.demo_auth_password)
                if config.demo_auth_enabled
                else None
            ),
        )
    finally:
        workflow.close()


@cache
def _agent() -> OpenAIAgent:
    return OpenAIAgent()


@cache
def _query_agent():
    agent = _agent()
    return make_llm_agent(
        agent,
        render_query_expansion_prompt,
        json_output=True,
        max_output_tokens=min(agent.max_output_tokens, 512),
    )


@cache
def _answer_agent():
    return make_llm_agent(_agent(), render_prompts)


if __name__ == "__main__":
    main()
