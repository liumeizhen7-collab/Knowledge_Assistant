from collections.abc import Callable
from functools import cache
import json
from json import JSONDecodeError
import logging
from typing import Any

from llama_index.embeddings.openai import OpenAIEmbedding
from openai import OpenAI

from app.config import get_config, get_openai_api_key
from app.ingest.normalize import dedupe_strings
from app.schemas import AnswerResult, RetrievedChunk


logger = logging.getLogger(__name__)


class OpenAIAgent:
    """OpenAI text generation client."""

    def __init__(self) -> None:
        config = get_config()
        self.client = OpenAI(api_key=get_openai_api_key())
        self.model = config.openai_model
        self.reasoning_effort = config.llm_reasoning_effort
        self.max_output_tokens = config.llm_max_output_tokens

    def generate_text(
        self,
        instructions: str,
        prompt: str,
        *,
        max_output_tokens: int | None = None,
    ) -> str:
        token_limit = max_output_tokens or self.max_output_tokens
        if token_limit < 1:
            raise ValueError("max_output_tokens must be at least 1.")

        response = self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=prompt,
            reasoning={"effort": self.reasoning_effort},
            max_output_tokens=token_limit,
        )
        return response.output_text.strip()

    def close(self) -> None:
        self.client.close()


def make_llm_agent(
    client: OpenAIAgent,
    render_prompt: Callable[..., tuple[str, str]],
    *,
    json_output: bool = False,
    max_output_tokens: int | None = None,
) -> Callable[..., Any]:
    def run(*args: Any, **kwargs: Any) -> Any:
        instructions, prompt = render_prompt(*args, **kwargs)
        response = client.generate_text(
            instructions,
            prompt,
            max_output_tokens=max_output_tokens,
        )
        if not json_output:
            return response

        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").strip()
            cleaned = cleaned[4:].strip() if cleaned.startswith("json") else cleaned
        return json.loads(cleaned)

    return run


def get_query(question: str) -> str:
    query = question.strip()
    if not query:
        raise ValueError("Question cannot be empty.")
    return query


def decompose_query(
    query_agent: Callable[[str, int], Any],
    query: str,
    max_sub_questions: int,
) -> list[str]:
    try:
        data = query_agent(query, max_sub_questions)
    except JSONDecodeError:
        logger.warning("Query decomposition returned non-JSON output.")
        return [query]

    queries = data.get("queries", []) if isinstance(data, dict) else data
    if not isinstance(queries, list):
        logger.warning("Query decomposition returned unexpected output: %s", data)
        return [query]
    return dedupe_strings([query, *(item for item in queries if isinstance(item, str))])


def generate_answer(
    answer_agent: Callable[[str, list[RetrievedChunk]], str],
    query: str,
    sources: list[RetrievedChunk],
) -> AnswerResult:
    return AnswerResult(answer=answer_agent(query, sources), sources=sources)


@cache
def get_embedding_model() -> OpenAIEmbedding:
    """Return the LlamaIndex OpenAI dense embedding model."""
    config = get_config()
    return OpenAIEmbedding(
        model=config.embedding_model,
        dimensions=config.embedding_dimensions,
        api_key=get_openai_api_key(),
    )
