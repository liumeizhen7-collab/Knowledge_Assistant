from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar


T = TypeVar("T")


def unique_by(values: Iterable[T], key: Callable[[T], Hashable]) -> list[T]:
    unique_values = []
    seen: set[Hashable] = set()
    for value in values:
        marker = key(value)
        if marker not in seen:
            unique_values.append(value)
            seen.add(marker)
    return unique_values


def keep_best_by(
    values: Iterable[T],
    key: Callable[[T], Hashable],
    score: Callable[[T], float],
) -> list[T]:
    best_values: dict[Hashable, T] = {}
    for value in values:
        marker = key(value)
        existing = best_values.get(marker)
        if existing is None or score(value) > score(existing):
            best_values[marker] = value
    return list(best_values.values())


def dedupe_strings(values: Iterable[str]) -> list[str]:
    unique_values = []
    seen = set()
    for value in values:
        cleaned = value.strip()
        normalized = normalize_text(cleaned)
        if normalized and normalized not in seen:
            unique_values.append(cleaned)
            seen.add(normalized)
    return unique_values


def normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()
