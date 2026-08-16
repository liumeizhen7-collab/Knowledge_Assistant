from functools import cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import get_config
from app.observability.tracing import trace_step
from app.schemas import RetrievedChunk


class RerankerService:
    """BGE cross-encoder reranker."""

    def __init__(self) -> None:
        config = get_config()
        self.model_name = config.reranker_model
        self.batch_size = config.reranker_batch_size
        self.max_length = config.reranker_max_length
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            dtype=torch.float32,
        ).to(self.device)
        self.model.eval()

    @trace_step(
        name="Rerank chunks",
        kind="RERANKER",
        attributes={"app.component": "bge"},
    )
    def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not chunks:
            return []

        scores = []
        pairs = [[question, chunk.text] for chunk in chunks]
        for start in range(0, len(pairs), self.batch_size):
            inputs = self.tokenizer(
                pairs[start : start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs, return_dict=True).logits.view(-1)
            scores.extend(torch.sigmoid(logits).float().cpu().tolist())

        ranked = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            chunk.model_copy(update={"score": score}) for chunk, score in ranked[:top_k]
        ]


@cache
def get_reranker_service() -> RerankerService:
    return RerankerService()
