"""
Shared fixtures for end-to-end tests.

These fixtures load the REAL all-MiniLM-L6-v2 embedding model (~90 MB).
The model is downloaded on first use and cached in ~/.cache/huggingface/hub/.

All e2e tests are marked @pytest.mark.slow.
Run with:  pytest tests/e2e/
Skip with: pytest -m "not slow"
"""

import pytest
from pathlib import Path

from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig, EmbeddingService
from src.app.ingestion_pipeline.ingestion_pipeline import PipelineConfig


# ── Model availability check ───────────────────────────────────────────────────

def _model_is_cached() -> bool:
    """Return True if all-MiniLM-L6-v2 appears to be in the HuggingFace cache."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    if not cache_root.exists():
        return False
    # The model folder name contains the model id with slashes replaced by --
    return any("all-MiniLM-L6-v2" in str(p) for p in cache_root.rglob("*") if p.is_dir())


# ── Session-scoped real embedding service ─────────────────────────────────────

@pytest.fixture(scope="session")
def real_embedding_service():
    """
    Load the real all-MiniLM-L6-v2 model once per pytest session.

    Session scope means the ~90 MB model is loaded exactly once regardless
    of how many e2e tests run. Tests that use this fixture are slow on first
    run (model download) but fast on subsequent runs (cached).
    """
    if not _model_is_cached():
        pytest.skip(
            "all-MiniLM-L6-v2 not found in HuggingFace cache. "
            "Run 'pytest tests/e2e/' once with internet access to download it."
        )
    service = EmbeddingService(EmbeddingConfig(model_name="all-MiniLM-L6-v2", device="cpu"))
    service.get_embeddings()  # force load now, not lazily inside a test
    return service


@pytest.fixture(scope="session")
def real_embeddings(real_embedding_service):
    """Return the loaded HuggingFaceEmbeddings object for direct use in tests."""
    return real_embedding_service.get_embeddings()


# ── Data directory with real files ────────────────────────────────────────────

@pytest.fixture()
def e2e_txt_file(tmp_path) -> Path:
    f = tmp_path / "rag_intro.txt"
    f.write_text(
        "Retrieval-Augmented Generation (RAG) is a technique that combines a retrieval "
        "system with a large language model. Instead of relying solely on the knowledge "
        "baked into the LLM during training, RAG fetches relevant context from an external "
        "knowledge base at query time and feeds it to the LLM as part of the prompt. "
        "This solves two key problems: LLMs have a knowledge cutoff date, and LLMs can "
        "hallucinate facts they were not trained on. With RAG, answers are grounded in "
        "real documents you control.",
        encoding="utf-8",
    )
    return f


@pytest.fixture()
def e2e_csv_file(tmp_path) -> Path:
    f = tmp_path / "embedding_models.csv"
    f.write_text(
        "model,dimensions,size_mb\n"
        "all-MiniLM-L6-v2,384,90\n"
        "all-mpnet-base-v2,768,420\n"
        "BGE-small-en,384,130\n"
        "E5-large,1024,1340\n",
        encoding="utf-8",
    )
    return f


@pytest.fixture()
def e2e_pdf_file(tmp_path) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    for i in range(1, 3):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, f"Chapter {i}: Vector Similarity Search")
        pdf.ln(10)
        pdf.multi_cell(
            0, 8,
            f"Vector similarity search uses approximate nearest-neighbour algorithms "
            f"such as HNSW to find the closest embeddings in high-dimensional space. "
            f"This is page {i} of the guide.",
        )
    out = tmp_path / "vector_search_guide.pdf"
    pdf.output(str(out))
    return out


@pytest.fixture()
def e2e_pipeline_config(tmp_path) -> PipelineConfig:
    """PipelineConfig for e2e tests — uses real model name, temp dirs."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    return PipelineConfig(
        data_dir=str(data_dir),
        store_path=str(store_dir),
        chunk_config=ChunkConfig(chunk_size=300, chunk_overlap=30),
        embedding_config=EmbeddingConfig(model_name="all-MiniLM-L6-v2", device="cpu", batch_size=8),
    )
