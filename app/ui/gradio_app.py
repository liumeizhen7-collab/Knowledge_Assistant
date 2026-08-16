import logging
from pathlib import Path
from typing import Any

import gradio as gr

from app.observability.tracing import trace_step


CSS = ".app {max-width: 1120px; margin: auto}"
logger = logging.getLogger(__name__)


@trace_step(name="Upload PDFs", kind="CHAIN")
def upload_for_ui(
    workflow: Any,
    file_paths: list[str] | str | None,
):
    if not file_paths:
        return [], "Select one or more PDF files first.", []

    paths = (
        [Path(file_paths)]
        if isinstance(file_paths, str)
        else [Path(file_path) for file_path in file_paths]
    )
    if any(path.suffix.lower() != ".pdf" for path in paths):
        return [], "Only PDF files are supported.", []

    try:
        results = workflow.run(file_paths=paths)
    except Exception as exc:
        logger.error(
            "PDF upload failed: filenames=%s error=%s",
            ", ".join(path.name for path in paths),
            exc,
        )
        return [], f"Upload failed: {exc}", []

    total_pages = sum(result.page_count for result in results)
    total_chunks = sum(result.chunk_count for result in results)
    file_rows = "\n".join(
        f"- `{result.filename}`: {result.page_count} pages, "
        f"{result.chunk_count} chunks"
        for result in results
    )
    status = (
        f"**Indexed {len(results)} PDF(s)**\n\n"
        f"{file_rows}\n\n"
        f"**Total:** {total_pages} pages, {total_chunks} chunks"
    )
    chat = [
        {
            "role": "assistant",
            "content": f"{len(results)} PDF(s) are ready. Ask a question.",
        }
    ]
    return [result.document_id for result in results], status, chat


@trace_step(name="Answer question", kind="CHAIN")
def ask_for_ui(
    workflow: Any,
    question: str,
    history: list[dict] | None,
    document_ids: list[str] | None,
):
    history = list(history or [])
    question = (question or "").strip()
    document_ids = list(document_ids or [])
    if not document_ids:
        history.append(
            {"role": "assistant", "content": "Upload one or more PDFs first."}
        )
        return "", history
    if not question:
        return "", history

    history.append({"role": "user", "content": question})
    try:
        result = workflow.run(document_ids=document_ids, question=question)
        answer = result.answer
        if sources := _format_sources(result.sources):
            answer += f"\n\n**Sources**\n\n{sources}"
    except Exception as exc:
        logger.error(
            "RAG request failed: document_ids=%s error=%s",
            ", ".join(document_ids),
            exc,
        )
        answer = f"Request failed: {exc}"

    history.append({"role": "assistant", "content": answer})
    return "", history


def build_ui(workflow: Any) -> gr.Blocks:
    with gr.Blocks(title="PDF RAG Assistant") as ui:
        document_ids = gr.State([])
        with gr.Column(elem_classes=["app"]):
            gr.Markdown(
                "# PDF RAG Assistant\n"
                "Upload one or more PDFs, then ask questions across all of them."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    pdfs = gr.File(
                        label="PDFs",
                        file_count="multiple",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    status = gr.Markdown(
                        "Upload one or more PDFs to index them together."
                    )
                with gr.Column(scale=2):
                    chat = gr.Chatbot(
                        label="Document Chat",
                        height=480,
                        placeholder="Upload one or more PDFs to begin.",
                        buttons=["copy"],
                    )
                    question = gr.Textbox(
                        label="Question",
                        placeholder="What are the main conclusions?",
                    )
                    with gr.Row():
                        ask = gr.Button("Ask", variant="primary")
                        gr.ClearButton([question, chat], value="Clear")

        pdfs.upload(
            lambda files: upload_for_ui(workflow, files),
            pdfs,
            [document_ids, status, chat],
        )
        ask.click(
            lambda text, messages, docs: ask_for_ui(workflow, text, messages, docs),
            [question, chat, document_ids],
            [question, chat],
        )
        question.submit(
            lambda text, messages, docs: ask_for_ui(workflow, text, messages, docs),
            [question, chat, document_ids],
            [question, chat],
        )
    return ui


def _format_sources(sources) -> str:
    sections = []
    for index, item in enumerate(sources, 1):
        excerpt = " ".join(item.text.split())
        sections.append(
            f"**[{index}] `{item.filename}`, page {item.page_number} "
            f"(score {item.score:.3f})**\n\n> {excerpt}"
        )
    return "\n\n".join(sections)
