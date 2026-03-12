"""
Shared fixtures for integration tests.

These fixtures provide:
  - stub_embeddings: deterministic 384-dim fake vectors (no model download)
  - txt_file / csv_file / pdf_file: real files written to tmp_path
  - pipeline_config: a PipelineConfig wired to temp dirs with stub embeddings

The stub embeddings are dimension-compatible with all-MiniLM-L6-v2 (384 floats),
so ChromaDB accepts them as real vectors. This lets integration tests exercise
the full ChromaDB API — persisting, querying, deleting — without downloading
the 90 MB embedding model.
"""

import hashlib
import random
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig
from src.app.ingestion_pipeline.ingestion_pipeline import IngestionPipeline, PipelineConfig


# ── Stub embedding implementation ──────────────────────────────────────────────

class _StubEmbeddings:
    """
    Deterministic fake embeddings — no model, no download, no GPU.

    Produces 384-dimensional float vectors derived from an MD5 hash of the
    input text. Same text always produces the same vector. ChromaDB accepts
    these as real vectors because the dimension matches all-MiniLM-L6-v2.
    """

    DIM = 384

    def _vec(self, text: str) -> list[float]:
        seed = int(hashlib.md5(text.encode(), usedforsecurity=False).hexdigest(), 16)
        rng = random.Random(seed)
        return [rng.gauss(0, 1) for _ in range(self.DIM)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def stub_embeddings():
    """Return a _StubEmbeddings instance ready to pass to ChromaVectorStore."""
    return _StubEmbeddings()


@pytest.fixture()
def txt_file(tmp_path) -> Path:
    """Write a small UTF-8 .txt file and return its path."""
    f = tmp_path / "notes.txt"
    f.write_text(
        "Retrieval-Augmented Generation combines a retrieval system with an LLM.\n"
        "The retrieval step fetches relevant context from an external knowledge base.\n"
        "This grounds the LLM answers in real documents rather than trained weights.\n",
        encoding="utf-8",
    )
    return f


@pytest.fixture()
def csv_file(tmp_path) -> Path:
    """Write a 5-row CSV file and return its path."""
    f = tmp_path / "models.csv"
    f.write_text(
        "name,parameters,context_window\n"
        "all-MiniLM-L6-v2,22M,512\n"
        "all-mpnet-base-v2,109M,514\n"
        "text-embedding-ada-002,,,\n"
        "BGE-small-en,33M,512\n"
        "E5-large,335M,512\n",
        encoding="utf-8",
    )
    return f


@pytest.fixture()
def pdf_file(tmp_path) -> Path:
    """Generate a real 2-page PDF using fpdf2 and return its path."""
    from fpdf import FPDF

    pdf = FPDF()
    for page_num in range(1, 3):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, f"Page {page_num}: Introduction to Vector Databases")
        pdf.ln(10)
        pdf.multi_cell(
            0,
            8,
            f"Vector databases store high-dimensional embeddings and support "
            f"approximate nearest-neighbour search. Page {page_num} content.",
        )
    out = tmp_path / "guide.pdf"
    pdf.output(str(out))
    return out


@pytest.fixture()
def data_dir(tmp_path, txt_file, csv_file) -> Path:
    """
    A data directory containing a TXT and a CSV file.

    The files are symlinked/copied from the per-test tmp_path into a
    'data' subdirectory so PipelineConfig.data_dir has a dedicated folder.
    """
    d = tmp_path / "data"
    d.mkdir()
    # Move files produced by the other fixtures into this directory
    (d / txt_file.name).write_bytes(txt_file.read_bytes())
    (d / csv_file.name).write_bytes(csv_file.read_bytes())
    return d


@pytest.fixture()
def store_dir(tmp_path) -> Path:
    """Empty directory for ChromaDB persistence and the manifest."""
    d = tmp_path / "store"
    d.mkdir()
    return d


@pytest.fixture()
def pipeline_config(data_dir, store_dir) -> PipelineConfig:
    """
    PipelineConfig wired to temp directories.

    The embedding model is intentionally left as the default name — the
    integration tests patch EmbeddingService.get_embeddings() to return the
    stub, so the model is never actually loaded.
    """
    return PipelineConfig(
        data_dir=str(data_dir),
        store_path=str(store_dir),
        chunk_config=ChunkConfig(chunk_size=200, chunk_overlap=20),
        embedding_config=EmbeddingConfig(model_name="all-MiniLM-L6-v2", batch_size=4),
    )


@pytest.fixture()
def pipeline(pipeline_config, stub_embeddings) -> IngestionPipeline:
    """
    IngestionPipeline with stub embeddings injected.

    Patches EmbeddingService.get_embeddings so no real model is loaded.
    The patch is applied for the lifetime of the test function.
    """
    with patch(
        "src.app.ingestion_pipeline.embedding_service.EmbeddingService.get_embeddings",
        return_value=stub_embeddings,
    ):
        yield IngestionPipeline(pipeline_config)
