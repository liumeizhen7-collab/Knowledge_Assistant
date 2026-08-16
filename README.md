# PDF RAG Assistant

Upload multiple PDFs and ask grounded questions with page-level sources.

The workflow uses query decomposition, hybrid Qdrant retrieval, BGE reranking,
`text-embedding-3-large`, and GPT-5.5.

## Architecture

```text
app/
├── workflow.py                # App entry point and visible workflow
├── config.py                  # Global configuration
├── schemas.py                 # Shared data models
├── ui/
│   └── gradio_app.py          # Gradio UI and event binding only
├── llm/
│   ├── openai_client.py       # OpenAI generation and embeddings
│   └── prompts/
│       └── version1/
│           ├── faithfulness.md
│           ├── rag.md
│           └── query_expansion.md
├── ingest/
│   ├── pdf.py                 # PDF parsing
│   ├── chunking.py            # Chunk construction
│   └── normalize.py           # Text normalization and dedupe
├── retrieval/
│   ├── hybrid_retrieve.py     # Dense + sparse retrieval
│   ├── query_cache.py         # Redis semantic cache for decomposed queries
│   ├── vector_store.py        # Embedded Qdrant store
│   └── reranker.py            # BGE reranker
├── evaluation/
│   ├── financebench.py        # FinanceBench runner
│   ├── pipeline.py            # Dataset loading, indexing, and RAG run
│   └── evaluate.py            # Numeric, faithfulness, and hit@k metrics
└── observability/
    ├── logging.py
    └── tracing.py
```

## Run

Docker Compose is the only supported runtime.

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then run:

```bash
docker compose up --build
```

Open http://localhost:8000.

The first startup is especially slow because the app downloads the CPU reranker
model (`BAAI/bge-reranker-base`) and the sparse retrieval model. Docker volumes
cache these models, so later starts are much faster. The first Docker build can
also take a while because it installs the Python dependencies.

```bash
docker compose logs --follow app
docker compose down
```

## Workflow

`app/workflow.py` shows the application flow in `PDFRAGWorkflow.run(...)` while
keeping implementation details in their own modules:

```text
run(file_paths=...):
load_pdfs -> parse_pdfs -> chunk_pdfs -> index_chunks

run(document_ids=..., question=...):
get_query -> decompose_query -> query cache -> retrieve -> cache miss write
-> dedupe_chunks -> reranker -> generate_answer
```

## Evaluation

FinanceBench evaluation is available through the Hugging Face dataset:

```python
from datasets import load_dataset

ds = load_dataset("PatronusAI/financebench")
```

Run the evaluation:

```bash
python -m app.evaluation.financebench
```

Change `LIMIT`, `HIT_KS`, `COLLECTION`, or `SKIP_FAITHFULNESS` in
`app/evaluation/financebench.py` when you want a different evaluation setup.

The script reports:

* `numeric_accuracy`: whether all numeric values in the reference answer appear
  in the generated answer within tolerance.
* `faithfulness_score`: LLM-judged support of the generated answer by the
  retrieved sources.
* `hit_at_k`: whether the retrieved top-k sources include a gold evidence page.

By default it uses FinanceBench evidence pages as the evaluation corpus.

## Configuration

`app/config.py` is the single source for defaults and validation. Each
setting can also be overridden from `.env`, including model names, retrieval
limits, chunking, reranking, tracing, logging, and Gradio upload/server options.

Use `.env` for secrets and local runtime overrides. The only required value is
`OPENAI_API_KEY`.

Optional demo login is disabled by default. For a simple Gradio username/password
screen, set `DEMO_AUTH_ENABLED=true`, `DEMO_AUTH_USERNAME`, and
`DEMO_AUTH_PASSWORD` in `.env`.

Semantic caching is enabled by default with RedisVL on Redis Stack. After query
decomposition, each sub-question is checked against the cache; cached similar
sub-questions reuse stored retrieved chunks, while cache misses run normal
retrieval and then write back. Tune `SEMANTIC_CACHE_THRESHOLD` or disable it with
`SEMANTIC_CACHE_ENABLED=false`.

The reranker runs on CPU. Qdrant data and downloaded models persist in Docker
volumes. Redis cache data persists in the `redis_data` volume. Phoenix tracing
is optional and controlled by `TRACING_ENABLED`.

Only PDFs with an existing text layer are supported. Scanned PDFs require OCR.
