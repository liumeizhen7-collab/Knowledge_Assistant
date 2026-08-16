from dataclasses import dataclass
from functools import cache
import os
from pathlib import Path


OPENAI_MODEL = "gpt-5.5"
EMBEDDING_MODEL = "text-embedding-3-large"
RERANKER_MODEL = "BAAI/bge-reranker-base"
QDRANT_PATH = "data/qdrant"
QDRANT_COLLECTION = "pdf_chunks_hybrid"
SPARSE_MODEL = "Qdrant/bm25"
EMBEDDING_DIMENSIONS = 3072
LLM_REASONING_EFFORT = "high"
LLM_MAX_OUTPUT_TOKENS = 4096
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
SIMILARITY_TOP_K = 20
SPARSE_TOP_K = 20
HYBRID_ALPHA = 0.5
RERANK_TOP_K = 5
RERANKER_BATCH_SIZE = 2
RERANKER_MAX_LENGTH = 512
QUERY_EXPANSION_MAX_SUB_QUESTIONS = 5
MAX_UPLOAD_MB = 30
GRADIO_SERVER_NAME = "0.0.0.0"
GRADIO_SERVER_PORT = 8000
DEMO_AUTH_ENABLED = False
DEMO_AUTH_USERNAME = ""
DEMO_AUTH_PASSWORD = ""
LOG_LEVEL = "INFO"
TRACING_ENABLED = False
TRACE_AUTO_INSTRUMENT = True
TRACE_BATCH = True
PHOENIX_PROJECT_NAME = "pdf-rag-assistant"
PHOENIX_PROTOCOL = "http/protobuf"
SEMANTIC_CACHE_ENABLED = True
REDIS_URL = "redis://redis:6379/0"
SEMANTIC_CACHE_NAMESPACE = "rag"
SEMANTIC_CACHE_THRESHOLD = 0.92
REASONING_EFFORTS = ("medium", "high", "xhigh")


@dataclass(frozen=True)
class AppConfig:
    """Validated application settings."""

    openai_model: str
    embedding_model: str
    reranker_model: str
    qdrant_path: Path
    qdrant_collection: str
    sparse_model: str
    embedding_dimensions: int
    llm_reasoning_effort: str
    llm_max_output_tokens: int
    chunk_size: int
    chunk_overlap: int
    similarity_top_k: int
    sparse_top_k: int
    hybrid_alpha: float
    rerank_top_k: int
    reranker_batch_size: int
    reranker_max_length: int
    query_expansion_max_sub_questions: int
    max_upload_mb: int
    gradio_server_name: str
    gradio_server_port: int
    demo_auth_enabled: bool
    demo_auth_username: str
    demo_auth_password: str
    log_level: str
    tracing_enabled: bool
    trace_auto_instrument: bool
    trace_batch: bool
    phoenix_project_name: str
    phoenix_protocol: str
    semantic_cache_enabled: bool
    redis_url: str
    semantic_cache_namespace: str
    semantic_cache_threshold: float


@cache
def get_config() -> AppConfig:
    """Return validated application settings."""
    config = AppConfig(
        openai_model=_env("OPENAI_MODEL", OPENAI_MODEL),
        embedding_model=_env("EMBEDDING_MODEL", EMBEDDING_MODEL),
        reranker_model=_env("RERANKER_MODEL", RERANKER_MODEL),
        qdrant_path=Path(_env("QDRANT_PATH", QDRANT_PATH)),
        qdrant_collection=_env("QDRANT_COLLECTION", QDRANT_COLLECTION),
        sparse_model=_env("SPARSE_MODEL", SPARSE_MODEL),
        embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", EMBEDDING_DIMENSIONS),
        llm_reasoning_effort=_env(
            "LLM_REASONING_EFFORT",
            LLM_REASONING_EFFORT,
        ).lower(),
        llm_max_output_tokens=_env_int(
            "LLM_MAX_OUTPUT_TOKENS",
            LLM_MAX_OUTPUT_TOKENS,
        ),
        chunk_size=_env_int("CHUNK_SIZE", CHUNK_SIZE),
        chunk_overlap=_env_int("CHUNK_OVERLAP", CHUNK_OVERLAP),
        similarity_top_k=_env_int("SIMILARITY_TOP_K", SIMILARITY_TOP_K),
        sparse_top_k=_env_int("SPARSE_TOP_K", SPARSE_TOP_K),
        hybrid_alpha=_env_float("HYBRID_ALPHA", HYBRID_ALPHA),
        rerank_top_k=_env_int("RERANK_TOP_K", RERANK_TOP_K),
        reranker_batch_size=_env_int("RERANKER_BATCH_SIZE", RERANKER_BATCH_SIZE),
        reranker_max_length=_env_int("RERANKER_MAX_LENGTH", RERANKER_MAX_LENGTH),
        query_expansion_max_sub_questions=_env_int(
            "QUERY_EXPANSION_MAX_SUB_QUESTIONS",
            QUERY_EXPANSION_MAX_SUB_QUESTIONS,
        ),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", MAX_UPLOAD_MB),
        gradio_server_name=_env("GRADIO_SERVER_NAME", GRADIO_SERVER_NAME),
        gradio_server_port=_env_int("GRADIO_SERVER_PORT", GRADIO_SERVER_PORT),
        demo_auth_enabled=_env_bool("DEMO_AUTH_ENABLED", DEMO_AUTH_ENABLED),
        demo_auth_username=_env("DEMO_AUTH_USERNAME", DEMO_AUTH_USERNAME),
        demo_auth_password=_env("DEMO_AUTH_PASSWORD", DEMO_AUTH_PASSWORD),
        log_level=_env("LOG_LEVEL", LOG_LEVEL),
        tracing_enabled=_env_bool("TRACING_ENABLED", TRACING_ENABLED),
        trace_auto_instrument=_env_bool(
            "TRACE_AUTO_INSTRUMENT",
            TRACE_AUTO_INSTRUMENT,
        ),
        trace_batch=_env_bool("TRACE_BATCH", TRACE_BATCH),
        phoenix_project_name=_env("PHOENIX_PROJECT_NAME", PHOENIX_PROJECT_NAME),
        phoenix_protocol=_env("PHOENIX_PROTOCOL", PHOENIX_PROTOCOL),
        semantic_cache_enabled=_env_bool(
            "SEMANTIC_CACHE_ENABLED",
            SEMANTIC_CACHE_ENABLED,
        ),
        redis_url=_env("REDIS_URL", REDIS_URL),
        semantic_cache_namespace=_env(
            "SEMANTIC_CACHE_NAMESPACE",
            SEMANTIC_CACHE_NAMESPACE,
        ),
        semantic_cache_threshold=_env_float(
            "SEMANTIC_CACHE_THRESHOLD",
            SEMANTIC_CACHE_THRESHOLD,
        ),
    )
    _validate(config)
    return config


def get_openai_api_key() -> str:
    """Return the required OpenAI API key from the environment."""
    api_key = _env("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY")
    return api_key


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw_value = _env(name, str(default))
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _env_float(name: str, default: float) -> float:
    raw_value = _env(name, str(default))
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _validate(config: AppConfig) -> None:
    """Validate settings that have cross-field constraints."""
    if not config.openai_model:
        raise ValueError("OPENAI_MODEL cannot be empty.")
    if not config.embedding_model:
        raise ValueError("EMBEDDING_MODEL cannot be empty.")
    if not config.reranker_model:
        raise ValueError("RERANKER_MODEL cannot be empty.")
    if not config.qdrant_collection:
        raise ValueError("QDRANT_COLLECTION cannot be empty.")
    if not config.sparse_model:
        raise ValueError("SPARSE_MODEL cannot be empty.")
    if config.embedding_dimensions < 1:
        raise ValueError("EMBEDDING_DIMENSIONS must be at least 1.")
    if config.llm_reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(
            "LLM_REASONING_EFFORT must be one of: " + ", ".join(REASONING_EFFORTS)
        )
    if config.llm_max_output_tokens < 1:
        raise ValueError("LLM_MAX_OUTPUT_TOKENS must be at least 1.")
    if config.chunk_size < 1:
        raise ValueError("CHUNK_SIZE must be at least 1.")
    if config.chunk_overlap < 0:
        raise ValueError("CHUNK_OVERLAP cannot be negative.")
    if config.chunk_overlap >= config.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if config.similarity_top_k < 1:
        raise ValueError("SIMILARITY_TOP_K must be at least 1.")
    if config.sparse_top_k < 1:
        raise ValueError("SPARSE_TOP_K must be at least 1.")
    if config.rerank_top_k < 1:
        raise ValueError("RERANK_TOP_K must be at least 1.")
    if config.reranker_batch_size < 1:
        raise ValueError("RERANKER_BATCH_SIZE must be at least 1.")
    if config.reranker_max_length < 1:
        raise ValueError("RERANKER_MAX_LENGTH must be at least 1.")
    if config.query_expansion_max_sub_questions < 1:
        raise ValueError("QUERY_EXPANSION_MAX_SUB_QUESTIONS must be at least 1.")
    if config.max_upload_mb < 1:
        raise ValueError("MAX_UPLOAD_MB must be at least 1.")
    if config.gradio_server_port < 1:
        raise ValueError("GRADIO_SERVER_PORT must be at least 1.")
    if config.demo_auth_enabled and (
        not config.demo_auth_username or not config.demo_auth_password
    ):
        raise ValueError(
            "DEMO_AUTH_USERNAME and DEMO_AUTH_PASSWORD are required when "
            "DEMO_AUTH_ENABLED is true."
        )
    if not config.log_level:
        raise ValueError("LOG_LEVEL cannot be empty.")
    if not config.phoenix_project_name:
        raise ValueError("PHOENIX_PROJECT_NAME cannot be empty.")
    if not config.phoenix_protocol:
        raise ValueError("PHOENIX_PROTOCOL cannot be empty.")
    if config.semantic_cache_enabled and not config.redis_url:
        raise ValueError("REDIS_URL cannot be empty when semantic cache is enabled.")
    if config.semantic_cache_enabled and not config.semantic_cache_namespace:
        raise ValueError(
            "SEMANTIC_CACHE_NAMESPACE cannot be empty when semantic cache is enabled."
        )
    if not 0 <= config.semantic_cache_threshold <= 1:
        raise ValueError("SEMANTIC_CACHE_THRESHOLD must be between 0 and 1.")
    if not 0 <= config.hybrid_alpha <= 1:
        raise ValueError("HYBRID_ALPHA must be between 0 and 1.")
    if config.rerank_top_k > max(config.similarity_top_k, config.sparse_top_k):
        raise ValueError(
            "RERANK_TOP_K must be no larger than SIMILARITY_TOP_K or SPARSE_TOP_K."
        )
