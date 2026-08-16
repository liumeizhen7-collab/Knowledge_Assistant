import inspect
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import cache, wraps
from time import perf_counter
from typing import Any

from app.config import get_config
from app.observability.logging import indent_logs


logger = logging.getLogger(__name__)


@cache
def configure_tracing() -> Any | None:
    config = get_config()
    if not config.tracing_enabled:
        return None

    from phoenix.otel import register

    return register(
        project_name=config.phoenix_project_name,
        auto_instrument=config.trace_auto_instrument,
        batch=config.trace_batch,
        protocol=config.phoenix_protocol,
        verbose=False,
    )


def shutdown_tracing(timeout_millis: int = 5000) -> None:
    provider = configure_tracing()
    if provider is not None:
        provider.force_flush(timeout_millis=timeout_millis)
        provider.shutdown()


def trace_step(
    name: str | None = None,
    *,
    kind: str = "CHAIN",
    attributes: Mapping[str, object] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        span_name = name or f"{target.__module__}.{target.__qualname__}"
        span_attributes = {
            "openinference.span.kind": kind.strip().upper(),
            "app.step": span_name,
            **dict(attributes or {}),
        }

        if inspect.iscoroutinefunction(target):

            @wraps(target)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with _step(target.__module__, span_name, span_attributes):
                    return await target(*args, **kwargs)

            return async_wrapper

        @wraps(target)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with _step(target.__module__, span_name, span_attributes):
                return target(*args, **kwargs)

        return sync_wrapper

    return decorator


def _get_tracer(name: str = "app") -> Any:
    from opentelemetry import trace

    configure_tracing()
    return trace.get_tracer(name)


@contextmanager
def _step(
    module: str,
    span_name: str,
    attributes: Mapping[str, object],
) -> Iterator[None]:
    started = perf_counter()
    error = None
    logger.info("[START] %s", span_name)
    try:
        from opentelemetry.trace import Status, StatusCode

        with indent_logs(), _get_tracer(module).start_as_current_span(
            span_name,
            attributes=attributes,
        ) as span:
            yield
            span.set_status(Status(StatusCode.OK))
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration_ms = (perf_counter() - started) * 1000
        if error is None:
            logger.info(
                "[END] %s | status=ok | duration=%.2f ms",
                span_name,
                duration_ms,
            )
        else:
            logger.error(
                "[END] %s | status=error | duration=%.2f ms | error=%s: %s",
                span_name,
                duration_ms,
                type(error).__name__,
                error,
            )
