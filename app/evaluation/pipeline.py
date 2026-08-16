import os
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from datasets import load_dataset
from llama_index.core.schema import TextNode

from app.config import get_config
from app.evaluation.evaluate import (
    faithfulness_score,
    hit_at_k,
    numeric_accuracy,
    summarize,
    to_int,
)
from app.llm.openai_client import OpenAIAgent, make_llm_agent
from app.llm.prompts import render_faithfulness_prompt
from app.retrieval.vector_store import get_vector_store
from app.workflow import PDFRAGWorkflow


def run_financebench(
    *,
    limit: int,
    hit_ks: list[int],
    collection: str,
    skip_faithfulness: bool,
) -> dict[str, Any]:
    os.environ.setdefault("QDRANT_COLLECTION", collection)
    get_config.cache_clear()
    rows = list(load_dataset("PatronusAI/financebench")["train"])[:limit]
    return evaluate_rows(rows, hit_ks, skip_faithfulness)


def evaluate_rows(
    rows: list[dict[str, Any]],
    hit_ks: list[int],
    skip_faithfulness: bool,
) -> dict[str, Any]:
    index_evidence(rows)
    workflow = PDFRAGWorkflow()
    judge_client = None if skip_faithfulness else OpenAIAgent()
    faithfulness_agent = (
        None
        if judge_client is None
        else make_llm_agent(
            judge_client,
            render_faithfulness_prompt,
            json_output=True,
            max_output_tokens=128,
        )
    )
    records = []

    try:
        for row in rows:
            result = workflow.run(
                document_ids=document_ids(row),
                question=row["question"],
                top_k=max(hit_ks),
            )
            records.append(
                {
                    "numeric": numeric_accuracy(result.answer, row["answer"]),
                    "faithfulness": faithfulness_score(
                        faithfulness_agent,
                        result.answer,
                        result.sources,
                    ),
                    "hit": {
                        str(k): hit_at_k(result.sources, row.get("evidence") or [], k)
                        for k in hit_ks
                    },
                }
            )
    finally:
        if judge_client:
            judge_client.close()
        workflow.close()

    return summarize(records, hit_ks)


def index_evidence(rows: list[dict[str, Any]]) -> None:
    nodes = []
    seen = set()
    for row in rows:
        for evidence in row.get("evidence") or []:
            text = (
                evidence.get("evidence_text_full_page")
                or evidence.get("evidence_text")
                or ""
            ).strip()
            if not text:
                continue

            doc_name = evidence.get("doc_name") or row.get("doc_name") or "unknown"
            page_number = to_int(evidence.get("evidence_page_num"))
            node_id = str(uuid5(NAMESPACE_URL, f"{doc_name}:{page_number}:{text}"))
            if node_id in seen:
                continue

            seen.add(node_id)
            nodes.append(make_node(node_id, text, doc_name, page_number))

    if nodes:
        get_vector_store().index.insert_nodes(nodes)


def make_node(node_id: str, text: str, doc_name: str, page_number: int) -> TextNode:
    excluded = ["document_id", "filename", "page_number"]
    return TextNode(
        id_=node_id,
        text=text,
        metadata={
            "document_id": doc_name,
            "filename": doc_name,
            "page_number": page_number,
        },
        excluded_embed_metadata_keys=excluded,
        excluded_llm_metadata_keys=excluded,
    )


def document_ids(row: dict[str, Any]) -> list[str]:
    ids = [item.get("doc_name") for item in row.get("evidence") or []]
    if row.get("doc_name"):
        ids.append(row["doc_name"])
    return list(dict.fromkeys(item for item in ids if item))
