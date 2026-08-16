from collections.abc import Mapping, Sequence
from pathlib import Path

from app.schemas import RetrievedChunk


PROMPT_DIR = Path(__file__).parent
SYSTEM_HEADING = "## System Prompt"
USER_HEADING = "## User Prompt"


def render_prompts(
    question: str,
    sources: Sequence[RetrievedChunk],
) -> tuple[str, str]:
    references = "\n\n".join(
        f"[{index}] File: {source.filename}, page {source.page_number}\n"
        f"{source.text}"
        for index, source in enumerate(sources, start=1)
    )
    system_prompt, user_prompt = _read_prompt("rag.md")
    return system_prompt, _render(
        user_prompt,
        {"question": question, "references": references or "(none)"},
    )


def render_query_expansion_prompt(
    question: str,
    max_sub_questions: int,
) -> tuple[str, str]:
    system_prompt, user_prompt = _read_prompt("query_expansion.md")
    return _render(
        system_prompt,
        {"max_sub_questions": max_sub_questions},
    ), _render(user_prompt, {"question": question})


def render_faithfulness_prompt(
    answer: str,
    sources: Sequence[RetrievedChunk],
) -> tuple[str, str]:
    source_text = "\n\n".join(
        f"[{index}] {source.filename}, page {source.page_number}\n{source.text}"
        for index, source in enumerate(sources, start=1)
    )
    system_prompt, user_prompt = _read_prompt("faithfulness.md")
    return system_prompt, _render(
        user_prompt,
        {"answer": answer, "sources": source_text or "(none)"},
    )


def _read_prompt(filename: str) -> tuple[str, str]:
    content = (PROMPT_DIR / filename).read_text(encoding="utf-8")
    if SYSTEM_HEADING not in content or USER_HEADING not in content:
        raise ValueError(f"{filename} must contain system and user prompt headings.")

    system_section, user_section = content.split(USER_HEADING, maxsplit=1)
    system_prompt = system_section.split(SYSTEM_HEADING, maxsplit=1)[1].strip()
    user_prompt = user_section.strip()
    if not system_prompt or not user_prompt:
        raise ValueError(f"{filename} prompt sections cannot be empty.")
    return system_prompt, user_prompt


def _render(template: str, values: Mapping[str, object]) -> str:
    rendered = template
    for name, value in values.items():
        rendered = rendered.replace(f"{{{{{name}}}}}", str(value))
    return rendered
