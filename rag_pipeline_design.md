# RAG Pipeline — Architecture Design

## Overview

A production-quality Retrieval-Augmented Generation (RAG) pipeline exposed via a FastAPI HTTP layer. Accepts a user question through the `/ask` endpoint, retrieves relevant document chunks from ChromaDB, optionally reranks them via Cohere, assembles a context window, and generates a grounded answer using the configured LLM provider (Anthropic by default; OpenAI and Groq also supported). All pipeline steps are independently testable, configurable, and fail gracefully. Every run is traced end-to-end in LangSmith.

---

## Project Structure

```
book_rag/
├── src/
│   ├── api/                              # HTTP layer (FastAPI)
│   │   ├── main.py                       # FastAPI app, middleware, endpoints
│   │   ├── models.py                     # Pydantic request/response schemas
│   │   └── dependencies.py              # Singleton orchestrator + DI
│   └── app/
│       ├── ingestion_pipeline/           # Document loading, chunking, embedding, storage
│       └── rag_pipeline/
│           ├── llm_service.py            # Provider-agnostic LangChain chat wrapper
│           ├── query_understanding.py    # Step 1 — Clean + rewrite user query
│           ├── retriever.py              # Step 2 — ChromaDB similarity search
│           ├── reranker.py               # Step 3 — Cohere cross-encoder rerank
│           ├── context_builder.py        # Step 4 — Dedup, trim, format context
│           ├── prompt_builder.py         # Step 5 — Assemble prompt + call LLM
│           ├── observability.py          # LangSmith tracing + terminal metrics
│           └── rag_pipeline_orchestrator.py  # Orchestrator — ties all steps together
├── scripts/
│   ├── rag_pipeline.py                   # CLI entry point (for direct use)
│   └── ingestion_pipeline.py             # CLI entry point (build vector store)
├── tests/
│   ├── unit/                             # Fast mocked unit tests (~2s total)
│   ├── integration/                      # Real ChromaDB + stub embeddings (~10s)
│   └── e2e/                              # Real model + real provider API (~15-30s)
├── config.py                             # Project-wide defaults + env var setup
├── ingestion_pipeline_design.md          # Ingestion pipeline design
├── rag_pipeline_design.md                # This document
└── pyproject.toml
```

---

## End-to-End Request Flow

```
HTTP Client
    │
    │  POST /ask  {"query": "What is deep learning?", "top_k": 10, "top_n": 5}
    ▼
┌─────────────────────────────────────────────────────────┐
│  src/api/main.py  (FastAPI)                             │
│                                                         │
│  1. Request ID middleware  — attach UUID, log access    │
│  2. Pydantic validation    — reject blank/oversized     │
│  3. ask() endpoint         — call build_orchestrator()  │
└─────────────────────────────────────────────────────────┘
    │
    │  orchestrator.run(query)
    ▼
┌─────────────────────────────────────────────────────────┐
│  src/app/rag_pipeline/rag_pipeline_orchestrator.py      │
│                                                         │
│  Step 1 — query_understanding   Clean + validate query  │
│  Step 2 — retriever             ChromaDB top-k search   │
│  Step 3 — reranker              Cohere cross-encoder    │
│  Step 4 — context_builder       Dedup + format chunks   │
│  Step 5 — prompt_builder        Build prompt + LLM call │
│  Step 6 — observability         LangSmith trace + log   │
│                                                         │
│  returns RAGResponse {answer, sources, metrics, error}  │
└─────────────────────────────────────────────────────────┘
    │
    │  AskResponse {request_id, answer, sources, metrics, error}
    ▼
HTTP Client
    │
    └──► LangSmith UI  (smith.langchain.com → Projects → book_rag)
         Full trace waterfall: per-stage latency, token counts, inputs/outputs
```

---

## API Layer (`src/api/`)

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Submit a question; returns grounded answer with sources and metrics |
| `GET` | `/health` | Liveness + readiness probe for load balancers / k8s |

### `POST /ask` — Request / Response

**Request body:**
```json
{
  "query":  "What is deep learning?",
  "top_k":  10,
  "top_n":  5,
  "rerank": true
}
```

**Response body:**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "answer":     "Deep learning is a subfield of AI...",
  "sources":    ["book.pdf", "notes.txt"],
  "metrics": {
    "total_latency_ms":   4244.0,
    "stage_latencies_ms": {"retrieve": 2000.0, "llm_generate": 1500.0},
    "tokens":    {"input": 312, "output": 87, "total": 399},
    "retrieval": {"chunks_retrieved": 10, "chunks_after_rerank": 5, "context_chars": 2140}
  },
  "error": null
}
```

### Industry Standards Applied

| Feature | Implementation |
|---|---|
| Structured JSON logging | Every log line is a JSON object — ingestible by Datadog/CloudWatch/ELK |
| Request IDs | UUID per request; in all log lines + `X-Request-ID` response header |
| Startup warmup | Embedding model loaded once at boot via FastAPI lifespan, not on first request |
| Input validation | Pydantic rejects blank/oversized queries with HTTP 422 |
| Global 500 handler | Unexpected crashes return JSON, never HTML stack traces |
| `/health` endpoint | Reports `pipeline_ready: true/false` for load balancers |
| CORS | Configured (lock `allow_origins` down in production) |
| LangSmith tracing | Every `/ask` call creates a full trace at smith.langchain.com |

### Running the Server

```bash
# Development (auto-reload on code changes)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Production
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2
```

Interactive docs: http://localhost:8000/docs

---

## Pipeline Data Flow (internal steps)

```
User Query (raw string)
        │
        ▼  Step 1 — query_understanding.py
Cleaned + Rewritten Query    Strips whitespace; optional LLM rewrite for clarity
        │
        ▼  Step 2 — retriever.py
List[RetrievedChunk]         Top-k chunks from ChromaDB (cosine similarity search)
        │
        ▼  Step 3 — reranker.py
List[RetrievedChunk]         Top-n chunks reranked by Cohere cross-encoder
        │
        ▼  Step 4 — context_builder.py
Formatted Context String     Deduplicated, budget-trimmed, numbered passages
        │
        ▼  Step 5 — prompt_builder.py + llm_service.py
LLM Answer                   Provider API call with system prompt + context + query
        │
        ▼  Step 6 — observability.py
RAGResponse                  {answer, sources, metrics, error}
```

---

## Module Responsibilities

### `llm_service.py`

Wraps a LangChain chat model with a clean, testable interface. The provider is
selected by `config.LLM_PROVIDER` and the client class is chosen in `_build_client()`:
`ChatAnthropic`, `ChatOpenAI`, or `ChatGroq`.

| Class | Responsibility |
|---|---|
| `LLMConfig` | Provider, model name, temperature, max_tokens, timeout; API key env var is derived from the provider |
| `TokenUsage` | Tracks input + output tokens per call |
| `LLMResponse` | Structured return: content, usage, model name |
| `LLMService` | Lazy client init, generate(), generate_with_messages(), error classification |

**Key design decisions:**
- Lazy init: the chat client is created on the first call to `_get_client()`, not at import time
- Deferred imports: only the integration package for the configured provider is imported
- Error classification: `_classify_error()` maps 401/429/timeout patterns to human-readable messages
- Shared service: The orchestrator passes one `LLMService` instance to both `QueryProcessor` and `PromptBuilder`

---

### `query_understanding.py`

Cleans and optionally rewrites the raw user query before retrieval.

| Class/Function | Responsibility |
|---|---|
| `clean_query()` | Strip leading/trailing whitespace; collapse internal spaces |
| `rewrite_query()` | LLM-powered rewrite for clarity (optional, can be disabled) |
| `QueryConfig` | `rewrite_enabled`, `max_query_length` |
| `QueryResult` | `original`, `cleaned`, `rewritten` |
| `QueryProcessor` | Orchestrates clean → rewrite, with graceful fallback |

**Graceful degradation:** If the LLM rewrite fails, `QueryProcessor.process()` returns the cleaned query unchanged.

---

### `retriever.py`

Queries ChromaDB to find the most relevant document chunks.

| Class | Responsibility |
|---|---|
| `RetrieverConfig` | `store_path`, `embedding_model`, `top_k` |
| `RetrievedChunk` | `document`, `score` (cosine similarity), `rank` (1-based) |
| `RetrieverService` | Lazy ChromaDB + HuggingFaceEmbeddings init; `retrieve()`, `collection_count()` |

**Key design decisions:**
- Uses the same ChromaDB store as the ingestion pipeline — single source of truth
- Raises `FileNotFoundError` when `store_path` does not exist (not a silent empty list)
- Raises `ValueError` for empty queries
- Returns chunks sorted by cosine similarity (highest first), ranked 1..k

---

### `reranker.py`

Re-orders retrieved chunks using Cohere's cross-encoder for higher precision.

| Class | Responsibility |
|---|---|
| `RerankerConfig` | `top_n`, `model`, `api_key_env`, `enabled` |
| `RerankerService` | Calls `cohere.Client.rerank()`; returns top_n `RetrievedChunk` objects |

**Key design decisions:**
- `enabled=False` skips the API call entirely and returns `chunks[:top_n]` — useful for dev/test
- When enabled, replaces similarity scores with Cohere relevance scores (always 0-1)
- Raises `EnvironmentError` when `COHERE_API_KEY` is absent and `enabled=True`
- The orchestrator wraps `rerank()` in try/except and falls back to retriever order on failure

---

### `context_builder.py`

Transforms raw retrieved chunks into a clean, token-budgeted, formatted context string.

**Pipeline (applied in order):**

```
_clean_chunks()     Collapse whitespace; drop empty chunks
_deduplicate()      Remove near-duplicate chunks (MD5 of first 200 chars)
sort by score       Highest relevance score first
_trim_to_budget()   Keep chunks within token budget (always keep at least 1)
_format()           Number each chunk [1], [2], ...; include source filename
```

| Class | Responsibility |
|---|---|
| `ContextConfig` | `token_budget` (default 3000), `chars_per_token` (default 4.0), `include_source` |
| `ContextBuilder` | `build(chunks)` runs the full pipeline; sub-methods are individually testable |

---

### `prompt_builder.py`

Assembles the system prompt + context + query into a messages array and calls the LLM.

| Class | Responsibility |
|---|---|
| `PromptConfig` | `system_prompt` (overridable) |
| `PromptResult` | `answer`, `input_tokens`, `output_tokens`, `model` |
| `PromptBuilder` | `build_messages()` (no LLM call), `build_and_generate()` (LLM call) |

**System prompt instructs the LLM to:**
1. Answer strictly from the provided context — no outside knowledge
2. Cite sources using [N] reference numbers
3. Say "I don't have enough information" when context is insufficient
4. Be concise and factual

---

### `observability.py`

Tracks per-stage latency and token usage throughout the pipeline.

| Class | Responsibility |
|---|---|
| `PipelineMetrics` | Stores stage latencies, token counts, retrieval stats; `to_dict()` for JSON logging |
| `PipelineTracer` | `start(stage)`, `stop(stage)`, `record_tokens()`, `record_retrieval()`, `log_metrics()` |

**Logged output example:**
```
PIPELINE METRICS: {"query_preview": "What is RAG?", "tokens": {"input": 312, "output": 87, "total": 399}, "stage_latencies_ms": {"query_understanding": 1.2, "retrieve": 45.3, "rerank": 0.1, "context_build": 0.8, "llm_generate": 1823.4}, "retrieval": {"chunks_retrieved": 10, "chunks_after_rerank": 5, "context_chars": 2140}, "total_latency_ms": 1871.0}
```

---

### `rag_pipeline_orchestrator.py`

Ties all steps together into a single `run(query)` call.

| Class | Responsibility |
|---|---|
| `RAGPipelineConfig` | Aggregates all sub-configs (query, retriever, reranker, context, prompt, llm) |
| `RAGResponse` | `answer`, `sources` (unique filenames), `metrics` (dict), `error` (optional) |
| `RAGPipelineOrchestrator` | Runs all 7 steps; wraps each in try/except for graceful degradation |

**Failure modes:**

| Step fails | Behaviour |
|---|---|
| Query understanding | Logs warning; uses raw query; pipeline continues |
| Retrieve | Returns error `RAGResponse` immediately |
| Retrieve returns empty | Returns "no documents found" `RAGResponse` |
| Rerank | Logs warning; falls back to `retrieved[:top_n]`; pipeline continues |
| Context build | Continues with potentially empty context |
| LLM generate | Returns error `RAGResponse` with `error` field set |

---

## Configuration Reference

```python
RAGPipelineConfig(
    query_config    = QueryConfig(rewrite_enabled=False, max_query_length=500),
    retriever_config= RetrieverConfig(store_path="vector_store", top_k=10),
    reranker_config = RerankerConfig(enabled=True, top_n=5, model="rerank-english-v3.0"),
    context_config  = ContextConfig(token_budget=3000, chars_per_token=4.0, include_source=True),
    prompt_config   = PromptConfig(),   # uses default SYSTEM_PROMPT
    llm_config      = LLMConfig(),   # provider/model/temperature/max_tokens default from config.py
)
```

---

## Configuration

Non-secret settings live in `config.py` (defaults, overridable via env var).
Secrets live in `.env` (never committed to git).

| Setting | Where | Default |
|---|---|---|
| `LANGCHAIN_TRACING_V2` | `config.py` | `true` |
| `LANGCHAIN_PROJECT` | `config.py` | `book_rag` |
| `HF_HUB_DISABLE_PROGRESS_BARS` | `config.py` | `1` |
| `TOKENIZERS_PARALLELISM` | `config.py` | `false` |
| `LLM_PROVIDER` | `config.py` (env-overridable) | `anthropic` |
| `LLM_MODEL` | `config.py` (env-overridable) | `claude-sonnet-4-6` |
| `ANTHROPIC_API_KEY` | `.env` | — (required when provider is `anthropic`) |
| `COHERE_API_KEY` | `.env` | — (optional) |
| `LANGCHAIN_API_KEY` | `.env` | — (required for LangSmith) |

## API Keys Required

| Service | Environment Variable | Required |
|---|---|---|
| LLM provider | `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` | Yes — the one matching `LLM_PROVIDER`, for answer generation |
| Cohere (Reranker) | `COHERE_API_KEY` | Optional — set `rerank=false` to skip |
| LangSmith (Tracing) | `LANGCHAIN_API_KEY` | Optional — disable with `LANGCHAIN_TRACING_V2=false` |

---

## Test Strategy

### Three-Tier Test Architecture

| Tier | Location | Speed | Dependencies | Run command |
|---|---|---|---|---|
| Unit | `tests/unit/` | ~2s | All mocked | `pytest tests/unit/` |
| Integration | `tests/integration/` | ~10s | Real ChromaDB + stub embeddings | `pytest tests/integration/ -m "not slow"` |
| E2E | `tests/e2e/` | ~15-30s | Real provider API + real ChromaDB | `pytest tests/e2e/` |

### Unit Tests (`tests/unit/`)

Every RAG pipeline module has a corresponding unit test file. All external dependencies (ChromaDB, HuggingFaceEmbeddings, the chat client, Cohere) are mocked with `unittest.mock`.

| Test file | Module tested | Key coverage |
|---|---|---|
| `test_config.py` | `config.py` | All constants, types, defaults, env var setdefault semantics |
| `test_llm_service.py` | `llm_service.py` | Config defaults, token usage, error classification, message conversion, lazy init |
| `test_query_understanding.py` | `query_understanding.py` | clean_query, rewrite_query, QueryProcessor process(), LLM fallback |
| `test_retriever.py` | `retriever.py` | Config defaults, retrieve(), collection_count(), FileNotFoundError, empty query |
| `test_reranker.py` | `reranker.py` | Config defaults, enabled=False passthrough, Cohere API call, score replacement |
| `test_context_builder.py` | `context_builder.py` | clean, dedup, trim, format, full build() pipeline |
| `test_prompt_builder.py` | `prompt_builder.py` | build_messages(), build_and_generate(), system prompt, token delegation |
| `test_observability.py` | `observability.py` | PipelineMetrics, PipelineTracer, LangSmith span creation, graceful fallback |
| `test_api.py` | `src/api/` | `/health`, `/ask`, request ID middleware, input validation (422), 500 handler |

### Integration Tests (`tests/integration/`)

Use real ChromaDB on disk (via `tmp_path`). Stub embeddings replace HuggingFaceEmbeddings — same 384-dim vectors, no model download.

**Stub Embeddings Design:**
```python
class _StubEmbeddings:
    """Deterministic 384-dim vectors from MD5 hash — no model, no download."""
    def embed_documents(self, texts): ...  # MD5 → seeded random 384-float vector
    def embed_query(self, text): ...       # Same hash → same vector every run
```

| Test file | Coverage |
|---|---|
| `test_retrieval_pipeline.py` | RetrieverService with real ChromaDB, top_k, scores, ranks, FileNotFoundError |
| `test_reranker_integration.py` | Disabled reranker (no API key), real Cohere API (marked `@pytest.mark.slow`) |
| `test_llm_integration.py` | Mocked-client LLM tests + real provider API tests (marked `@pytest.mark.slow`) |

### E2E Tests (`tests/e2e/`)

Full pipeline tests. All marked `@pytest.mark.slow`. Skipped automatically when API keys are absent.

| Test file | Coverage |
|---|---|
| `test_full_pipeline.py` | Mocked-LLM full flow (no API key) + real provider full flow |
| `test_error_scenarios.py` | Retrieval failure, reranker fallback, LLM failure, missing API keys |
| `test_pipeline_e2e.py` | Ingestion pipeline with real embedding model (requires model cache) |

### Running Tests

```bash
# Fast: unit tests only (~2s)
pytest tests/unit/ -v

# Standard: unit + integration, skip real API calls (~12s)
pytest tests/unit/ tests/integration/ -m "not slow" -v

# Full: everything including real API calls
pytest tests/ -v

# Just the slow (real API) tests
pytest tests/ -m slow -v
```

---

## Dependency Summary

```toml
[tool.poetry.dependencies]
# API layer
fastapi           = ">=0.110.0"  # HTTP framework
uvicorn           = ">=0.29.0"   # ASGI server

# RAG pipeline
langchain-anthropic = ">=0.3.0"  # ChatAnthropic (default provider)
langchain-openai  = ">=0.2.0"    # ChatOpenAI
langchain-groq    = ">=0.2.0"    # ChatGroq
langchain-chroma  = ">=0.1.0"    # ChromaDB LangChain integration
langchain-community = ">=0.3.0"  # HuggingFaceEmbeddings
langsmith         = ">=0.1.0"    # LangSmith tracing SDK
cohere            = ">=5.0.0"    # Cohere rerank API
tiktoken          = ">=0.7.0"    # Token counting
chromadb          = ">=0.5.0"    # Vector database
sentence-transformers = ">=3.0.0"  # all-MiniLM-L6-v2 model
fpdf2             = ">=2.7.0"    # PDF generation in tests
```
