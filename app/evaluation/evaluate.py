from collections.abc import Callable
from json import JSONDecodeError
import re
from statistics import fmean
from typing import Any


NUMBER_RE = re.compile(r"[-+]?\(?\$?\d[\d,]*(?:\.\d+)?\)?\s*%?")
ABS_TOL = 0.01
REL_TOL = 0.001


def numeric_accuracy(predicted: str, expected: str) -> bool | None:
    gold_numbers = numbers(expected)
    if not gold_numbers:
        return None

    predicted_numbers = numbers(predicted)
    return bool(predicted_numbers) and all(
        any(
            abs(gold - guess) <= max(ABS_TOL, abs(gold) * REL_TOL)
            for guess in predicted_numbers
        )
        for gold in gold_numbers
    )


def hit_at_k(sources: list[Any], evidence_items: list[dict[str, Any]], k: int) -> bool:
    gold = [
        (
            str(item.get("doc_name", "")).casefold(),
            to_int(item.get("evidence_page_num")),
            " ".join((item.get("evidence_text") or "").split()).casefold()[:160],
        )
        for item in evidence_items
    ]

    for source in sources[:k]:
        source_text = " ".join(source.text.split()).casefold()
        for doc_name, page_number, evidence_text in gold:
            same_page = (
                doc_name == source.filename.casefold()
                and page_number == source.page_number
            )
            same_text = bool(evidence_text and evidence_text in source_text)
            if same_page or same_text:
                return True
    return False


def faithfulness_score(
    judge: Callable[[str, list[Any]], Any] | None,
    answer: str,
    sources: list[Any],
) -> float | None:
    if judge is None:
        return None

    try:
        data = judge(answer, sources)
    except JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None
    score = data.get("score")
    return float(score) if isinstance(score, (int, float)) else None


def summarize(records: list[dict[str, Any]], hit_ks: list[int]) -> dict[str, Any]:
    numeric = [row["numeric"] for row in records if row["numeric"] is not None]
    faithful = [
        row["faithfulness"] for row in records if row["faithfulness"] is not None
    ]
    return {
        "examples": len(records),
        "numeric_accuracy": fmean(numeric) if numeric else None,
        "faithfulness_score": fmean(faithful) if faithful else None,
        "hit_at_k": {
            str(k): fmean(row["hit"][str(k)] for row in records) if records else None
            for k in hit_ks
        },
    }


def numbers(text: str) -> list[float]:
    values = []
    for match in NUMBER_RE.finditer(text or ""):
        raw = match.group().strip()
        value = (
            raw.replace("$", "")
            .replace(",", "")
            .replace("%", "")
            .replace("(", "")
            .replace(")", "")
        )
        try:
            parsed = float(value)
        except ValueError:
            continue
        values.append(-parsed if raw.startswith("(") and raw.endswith(")") else parsed)
    return values


def to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
