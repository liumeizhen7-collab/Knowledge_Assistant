import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from app.config import get_config


_STEP_DEPTH: ContextVar[int] = ContextVar("log_step_depth", default=0)


class StepFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        record.step_indent = "  " * _STEP_DEPTH.get()
        return super().format(record)


def configure_logging(level: str | int | None = None) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StepFormatter("%(step_indent)s%(message)s"))
    logging.basicConfig(
        level=level or get_config().log_level,
        handlers=[handler],
        force=True,
    )


@contextmanager
def indent_logs() -> Iterator[None]:
    token = _STEP_DEPTH.set(_STEP_DEPTH.get() + 1)
    try:
        yield
    finally:
        _STEP_DEPTH.reset(token)
