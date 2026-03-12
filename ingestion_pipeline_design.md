# RAG Ingestion Pipeline — Architecture Design

## Overview

End-to-end RAG ingestion pipeline built with **LangChain** and **ChromaDB**. Loads documents from disk, chunks them, embeds them using a HuggingFace sentence transformer, and stores the vectors in ChromaDB for retrieval. Supports incremental ingestion — only new or changed files are processed on each run.

---

## Project Structure

```
book_rag/
├── data/                              # Raw source documents (PDF, TXT, CSV)
├── vector_store/                      # ChromaDB collection + manifest (auto-created)
│   ├── chroma.sqlite3                 # ChromaDB metadata, text, and collection config
│   ├── <uuid>/                        # HNSW vector index binary files
│   │   ├── data_level0.bin            # Embedding vectors
│   │   ├── header.bin
│   │   ├── length.bin
│   │   └── link_lists.bin
│   └── ingested_files.json            # Manifest — tracks ingested files by MD5 hash
├── src/
│   └── app/
│       └── ingestion_pipeline/
│           ├── base_loader.py         # Step 1 — Load documents from disk
│           ├── chunk_strategies.py    # Step 2 — Chunk documents into segments
│           ├── embedding_service.py   # Step 3 — Vend the HuggingFace embedding model
│           ├── vectordb_factory.py    # Step 4 — Embed + store vectors in ChromaDB
│           └── ingestion_pipeline.py  # Orchestrator — ties all steps together
├── tests/
│   ├── unit/                          # Unit tests — all dependencies mocked
│   ├── integration/                   # Integration tests — real files + real ChromaDB
│   └── e2e/                           # End-to-end tests — real model + real ChromaDB
├── config.py                          # Project-wide default configuration
├── ingestion_pipeline.py              # CLI entry point
├── main.py                            # Query entry point
├── design.md                          # This document
└── pyproject.toml
```

---

## Pipeline Data Flow

```
data/ (PDF, TXT, CSV files on disk)
        │
        ▼  Step 1 — base_loader.py
List[Document]          LangChain Documents with metadata (source, file_type, page)
        │
        ▼  Step 2 — chunk_strategies.py
List[Document]          Chunked segments with chunk_index metadata propagated
        │
        ▼  Step 3+4 — vectordb_factory.py  (embed + store merged)
ChromaDB                Vectors persisted to disk per batch — no full list in memory
        │
        ▼
ingested_files.json     Manifest updated with new file hashes
```

Embed and store are merged into a single batched step. Each batch is embedded and written to ChromaDB immediately, keeping memory usage proportional to `batch_size` rather than the total dataset size.

---

## Component Design

### 1. `base_loader.py` — Document Loading

**Responsibility:** Scan the data directory, filter files via MD5 manifest, and load new or changed files into LangChain Documents.

**Design patterns:** Strategy + Factory + Open/Closed Principle

| Class | Role |
|---|---|
| `DocumentLoader` | Abstract base — defines `load() -> List[Document]` |
| `PDFDocumentLoader` | Wraps `PyPDFLoader` — one Document per page |
| `TextDocumentLoader` | Wraps `TextLoader` — tries UTF-8 then latin-1 encoding |
| `CSVDocumentLoader` | Wraps `CSVLoader` — one Document per row |
| `LoaderFactory` | Maps extensions to loader classes; new formats added via `register()` |
| `DirectoryLoader` | Scans recursively, computes MD5, skips unchanged files, returns flat list |

**Output contract:** `Document(page_content, metadata)` where metadata includes `source` (absolute file path), `file_type`, and `page` (PDFs).

**Error handling:** A file that fails to load is logged and skipped — it does not stop the rest of the pipeline.

---

### 2. `chunk_strategies.py` — Chunking

**Responsibility:** Split loaded documents into smaller, overlapping segments suitable for embedding and retrieval.

**Design pattern:** Strategy

| Class | Role |
|---|---|
| `ChunkStrategy` | Abstract base — defines `split(documents) -> List[Document]` |
| `RecursiveCharacterChunkStrategy` | Default — wraps LangChain's `RecursiveCharacterTextSplitter` |
| `RowChunkStrategy` | CSV — passes each row through as its own chunk |
| `ChunkStrategySelector` | Routes documents to the correct strategy based on `file_type` metadata |
| `DocumentChunker` | Orchestrates multi-type chunking across a mixed document list |
| `ChunkConfig` | Dataclass — `chunk_size=1000`, `chunk_overlap=200` |

Every chunk inherits its parent document's metadata and gains a `chunk_index` field for traceability.

---

### 3. `embedding_service.py` — Embedding Model

**Responsibility:** Configure and vend the HuggingFace embedding model. Does not produce raw vectors directly — ChromaDB calls it internally via LangChain's interface.

**Design pattern:** Service with lazy initialisation

| Class | Role |
|---|---|
| `EmbeddingService` | Wraps `HuggingFaceEmbeddings` with lazy load on first call |
| `EmbeddingConfig` | Dataclass — `model_name`, `device` (cpu/cuda), `batch_size` |

Model used: **all-MiniLM-L6-v2** — 384-dimensional output, ~90 MB, strong general-purpose quality for English text. The model is loaded once and reused across all batches. If you change the model, the entire ChromaDB collection must be rebuilt (`--rebuild`).

---

### 4. `vectordb_factory.py` — Vector Storage

**Responsibility:** Embed document chunks in batches and persist them in ChromaDB. Supports deletion of stale vectors by source file for true incremental updates.

**Design patterns:** Abstract interface + Adapter + Factory

| Class | Role |
|---|---|
| `VectorStoreBackend` | Abstract interface — `embed_and_store`, `save`, `delete_by_source` |
| `ChromaVectorStore` | Concrete implementation wrapping LangChain's Chroma integration |
| `VectorDBFactory` | Creates and returns a `ChromaVectorStore` ready for use |

**ChromaDB specifics:**
- Auto-persists to disk on every write — `save()` is a no-op
- Stores vectors alongside metadata (source path, chunk text, file type)
- Supports filtered deletion by `metadata["source"]` — enables incremental updates without a full rebuild
- Uses SQLite for metadata + HNSW for vector indexing

**Incremental update flow:**
1. `DirectoryLoader` detects which files have changed (hash mismatch in manifest)
2. `delete_by_source(changed_files)` removes stale vectors from ChromaDB
3. `embed_and_store(new_chunks)` adds the freshly embedded chunks

---

### 5. `ingestion_pipeline.py` — Orchestrator

**Responsibility:** Compose all steps sequentially and expose a single `run(rebuild=False)` entry point.

| Class / Object | Role |
|---|---|
| `PipelineConfig` | Top-level config — aggregates `ChunkConfig`, `EmbeddingConfig`, paths |
| `PipelineResult` | Dataclass accumulating outputs across steps |
| `IngestionPipeline` | Runs steps, manages manifest, collects errors |

**Step flow:**
```
run()
  ├── _load_manifest()           read ingested_files.json (or {} if first run)
  ├── _load()                    DirectoryLoader → documents + new_file_hashes + changed_files
  │     └── early exit if no new/changed files
  ├── _chunk()                   DocumentChunker → chunks
  ├── _embed_and_store()         delete stale vectors → embed+store new chunks
  └── _update_manifest()         write updated ingested_files.json (only on success)
```

**Manifest (`ingested_files.json`):**
- Maps absolute file paths to MD5 hashes
- Written only after a fully successful run (no errors)
- Corrupt manifest raises `RuntimeError` — use `--rebuild` to reset

---

## Incremental Ingestion

Each pipeline run compares the MD5 hash of every file in `data/` against the manifest:

| Scenario | Action |
|---|---|
| File not in manifest | Load, embed, store — add to manifest |
| File in manifest, same hash | Skip entirely |
| File in manifest, different hash | Delete old vectors → re-embed → update manifest hash |
| `--rebuild` flag | Wipe ChromaDB collection → re-ingest everything from scratch |

---

## Configuration

All tunable defaults live in `config.py`. Override at runtime via CLI flags.

| Setting | Default | Description |
|---|---|---|
| `DATA_DIR` | `data` | Source document directory |
| `STORE_PATH` | `vector_store` | ChromaDB + manifest directory |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence transformer |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` or `cuda` |
| `EMBEDDING_BATCH_SIZE` | `32` | Chunks per embedding forward pass |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `LLM_MODEL` | `claude-sonnet-4-6` | Model ID for answer generation |
| `RAG_TOP_K` | `5` | Chunks retrieved per query |

---

## Test Strategy

Tests are organised into three tiers, each with a distinct purpose and speed profile.

```
tests/
├── unit/          no real files, no model, no ChromaDB  — ~2s
├── integration/   real files + real ChromaDB, stub model — ~10s
└── e2e/           real files + real ChromaDB + real model — ~15s
```

### Tier 1 — Unit Tests (`tests/unit/`)

**What:** Test each module in complete isolation. Every external dependency (ChromaDB, embedding model, file system, DirectoryLoader, DocumentChunker, VectorDBFactory) is replaced with `MagicMock`.

**How:** `unittest.mock.patch` and `MagicMock` throughout. No real files are created. No model is loaded. No ChromaDB is started.

**What it proves:** The logic and contracts of each class — does `_load()` correctly detect changed files? Does `embed_and_store` call `add_documents` the right number of times? Does a corrupt manifest raise `RuntimeError`?

**Files:**
| File | Module under test |
|---|---|
| `test_base_loader.py` | `base_loader.py` — MD5, LoaderFactory, DirectoryLoader |
| `test_chunk_strategies.py` | `chunk_strategies.py` — all strategy classes |
| `test_embedding_service.py` | `embedding_service.py` — lazy load, config |
| `test_vectordb_factory.py` | `vectordb_factory.py` — ChromaVectorStore, VectorDBFactory |
| `test_ingestion_pipeline.py` | `ingestion_pipeline.py` — orchestration, manifest helpers |

**Run:** `pytest tests/unit/`

---

### Tier 2 — Integration Tests (`tests/integration/`)

**What:** Test real interactions between components using real files on disk and a real ChromaDB instance. The embedding model is replaced with a **deterministic stub** — no 90 MB download required.

**The stub embeddings:** `_StubEmbeddings` in `conftest.py` produces 384-dimensional float vectors derived from an MD5 hash of the input text. The dimension matches `all-MiniLM-L6-v2` exactly, so ChromaDB accepts them as real vectors. Every ChromaDB API call — persist, query, delete, filter — is exercised against a real database.

**What it proves:** The full pipeline round-trip with real I/O:
- Files are actually read from disk and MD5-hashed
- Vectors are actually written to and deleted from ChromaDB
- `ingested_files.json` is actually created, read, and updated
- Incremental ingestion (skip, re-embed changed files) works end-to-end

**Files:**
| File | What it tests |
|---|---|
| `conftest.py` | Shared fixtures — stub embeddings, temp data dir, temp store dir |
| `test_directory_loader_integration.py` | Real file loading (TXT, CSV, PDF), MD5 stability, manifest filtering |
| `test_chroma_integration.py` | ChromaDB persistence, delete_by_source, rebuild, batch edge cases |
| `test_pipeline_integration.py` | Full pipeline — first run, second run, changed files, new files, rebuild, corrupt manifest |

**Run:** `pytest tests/integration/`

---

### Tier 3 — End-to-End Tests (`tests/e2e/`)

**What:** Run the complete pipeline with no mocks at all — real files, real ChromaDB, real `all-MiniLM-L6-v2` embedding model. This is as close to production as the test suite gets.

**Model caching:** The model is session-scoped — loaded once per `pytest` invocation regardless of how many e2e tests run. If the model is not in the HuggingFace cache (`~/.cache/huggingface/hub/`), tests are skipped automatically with a clear message.

**What it proves:**
- The real embedding model loads and produces 384-dim float vectors
- TXT, CSV, and PDF files all ingest successfully with real vectors
- ChromaDB stores and persists real embeddings
- Incremental ingestion (skip unchanged, count stable) works with real vectors
- Rebuild produces the same vector count as the original run
- **Semantic retrieval:** a query about RAG returns a chunk from the RAG document — the only test that validates the vectors are semantically meaningful

**Files:**
| File | What it tests |
|---|---|
| `conftest.py` | Session-scoped real model fixture, skip-if-not-cached guard |
| `test_pipeline_e2e.py` | Model sanity, TXT/CSV/PDF ingestion, incremental runs, rebuild, semantic query |

**Run:** `pytest tests/e2e/`

---

### Running Tests

| Command | What runs | Typical time |
|---|---|---|
| `pytest tests/unit/` | Unit tests only | ~2s |
| `pytest tests/integration/` | Integration tests only | ~10s |
| `pytest tests/e2e/` | E2E tests only (needs model) | ~15s |
| `pytest -m "not slow"` | Unit + integration | ~12s |
| `pytest` | Everything | ~27s |

All tests use `tmp_path` — they never touch your real `data/` folder or `vector_store/`. pytest keeps the last 3 runs in `%TEMP%\pytest-of-<user>\` for inspection.

---

## Cross-Cutting Concerns

| Concern | Approach |
|---|---|
| **Configuration** | Central `config.py` — all defaults in one place, overridable via CLI flags |
| **Logging** | Standard Python `logging` — each step logs input count, progress, and output count |
| **Error handling** | Non-fatal errors collected in `result.errors` — pipeline continues with remaining files |
| **Testability** | Every service class is independently instantiable without running the full pipeline |
| **Memory efficiency** | Embed+store merged into one batched step — peak memory proportional to `batch_size` |
| **Reproducibility** | Model name, chunk config, and store path are all config-driven and version-controlled |
