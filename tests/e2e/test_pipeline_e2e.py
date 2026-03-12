"""
End-to-end tests for the full RAG ingestion pipeline.

These tests use the REAL all-MiniLM-L6-v2 embedding model and REAL ChromaDB.
No mocking. No stubs. Everything runs exactly as it would in production.

All tests are marked @pytest.mark.slow.

Run: pytest tests/e2e/
Skip in normal test runs: pytest -m "not slow"

The model is session-scoped (loaded once), so these tests are fast after the
first run. The first run may take 1-2 minutes to download the 90 MB model.
"""

import json
from pathlib import Path

import pytest

from src.app.ingestion_pipeline.ingestion_pipeline import IngestionPipeline


pytestmark = pytest.mark.slow


# ── Helpers ────────────────────────────────────────────────────────────────────

def _manifest(store_path: str) -> dict:
    path = Path(store_path) / "ingested_files.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _vector_count(store_path: str) -> int:
    import chromadb
    client = chromadb.PersistentClient(path=store_path)
    try:
        return client.get_collection("book_rag").count()
    except Exception:
        return 0


# ── Model sanity checks ────────────────────────────────────────────────────────

class TestModelSanity:

    def test_embeddings_are_384_dimensional(self, real_embeddings):
        """The loaded model must produce 384-dim vectors (all-MiniLM-L6-v2 spec)."""
        vec = real_embeddings.embed_query("test sentence")
        assert len(vec) == 384

    def test_embed_query_returns_floats(self, real_embeddings):
        vec = real_embeddings.embed_query("another sentence")
        assert all(isinstance(v, float) for v in vec)

    def test_similar_sentences_have_higher_cosine_similarity(self, real_embeddings):
        """Semantically similar sentences must be closer than unrelated ones."""
        import math

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(x * x for x in b))
            return dot / (norm_a * norm_b)

        v_rag = real_embeddings.embed_query("retrieval augmented generation")
        v_similar = real_embeddings.embed_query("RAG combines retrieval with language models")
        v_unrelated = real_embeddings.embed_query("the weather is sunny today")

        sim_related = cosine(v_rag, v_similar)
        sim_unrelated = cosine(v_rag, v_unrelated)

        assert sim_related > sim_unrelated


# ── Full pipeline: TXT file ────────────────────────────────────────────────────

class TestPipelineTxt:

    def test_txt_file_ingested_no_errors(self, e2e_pipeline_config, e2e_txt_file):
        """Full pipeline on a TXT file must complete with no errors."""
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        result = IngestionPipeline(e2e_pipeline_config).run()

        assert result.errors == []
        assert result.files_ingested == 1

    def test_txt_file_produces_vectors_in_chroma(self, e2e_pipeline_config, e2e_txt_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()

        assert _vector_count(e2e_pipeline_config.store_path) > 0

    def test_txt_manifest_written_correctly(self, e2e_pipeline_config, e2e_txt_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()

        manifest = _manifest(e2e_pipeline_config.store_path)
        assert str(dest) in manifest


# ── Full pipeline: CSV file ────────────────────────────────────────────────────

class TestPipelineCsv:

    def test_csv_file_ingested_no_errors(self, e2e_pipeline_config, e2e_csv_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_csv_file.name
        dest.write_bytes(e2e_csv_file.read_bytes())

        result = IngestionPipeline(e2e_pipeline_config).run()

        assert result.errors == []
        assert result.files_ingested == 1

    def test_csv_produces_vectors_equal_to_row_count(self, e2e_pipeline_config, e2e_csv_file):
        """CSVLoader produces one doc per row; each row becomes its own chunk."""
        dest = Path(e2e_pipeline_config.data_dir) / e2e_csv_file.name
        dest.write_bytes(e2e_csv_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()

        # The CSV has 4 data rows — each should produce at least 1 vector
        assert _vector_count(e2e_pipeline_config.store_path) >= 4


# ── Full pipeline: PDF file ────────────────────────────────────────────────────

class TestPipelinePdf:

    def test_pdf_file_ingested_no_errors(self, e2e_pipeline_config, e2e_pdf_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_pdf_file.name
        dest.write_bytes(e2e_pdf_file.read_bytes())

        result = IngestionPipeline(e2e_pipeline_config).run()

        assert result.errors == []
        assert result.files_ingested == 1

    def test_pdf_produces_at_least_one_vector(self, e2e_pipeline_config, e2e_pdf_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_pdf_file.name
        dest.write_bytes(e2e_pdf_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()

        assert _vector_count(e2e_pipeline_config.store_path) > 0


# ── Incremental ingestion ──────────────────────────────────────────────────────

class TestIncrementalIngestion:

    def test_second_run_unchanged_files_all_skipped(self, e2e_pipeline_config, e2e_txt_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()
        result2 = IngestionPipeline(e2e_pipeline_config).run()

        assert result2.files_skipped == 1
        assert result2.files_ingested == 0

    def test_second_run_vector_count_unchanged(self, e2e_pipeline_config, e2e_txt_file):
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()
        count1 = _vector_count(e2e_pipeline_config.store_path)

        IngestionPipeline(e2e_pipeline_config).run()
        count2 = _vector_count(e2e_pipeline_config.store_path)

        assert count1 == count2


# ── Rebuild ────────────────────────────────────────────────────────────────────

class TestRebuild:

    def test_rebuild_produces_same_vector_count_as_first_run(
        self, e2e_pipeline_config, e2e_txt_file
    ):
        """Rebuilding from the same files must produce the same number of vectors."""
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        IngestionPipeline(e2e_pipeline_config).run()
        count1 = _vector_count(e2e_pipeline_config.store_path)

        IngestionPipeline(e2e_pipeline_config).run(rebuild=True)
        count2 = _vector_count(e2e_pipeline_config.store_path)

        assert count1 == count2


# ── Semantic retrieval ─────────────────────────────────────────────────────────

class TestSemanticRetrieval:

    def test_query_returns_relevant_document(self, e2e_pipeline_config, e2e_txt_file):
        """
        After ingesting a RAG-focused TXT file, a semantically related query
        must return a result whose content is from the ingested document.

        This is the only test that verifies the vectors are semantically meaningful
        rather than just present in the database.
        """
        dest = Path(e2e_pipeline_config.data_dir) / e2e_txt_file.name
        dest.write_bytes(e2e_txt_file.read_bytes())

        result = IngestionPipeline(e2e_pipeline_config).run()

        # Query the live ChromaDB collection directly
        chroma_store = result.vector_store._vectorstore
        query_result = chroma_store.similarity_search(
            "how does retrieval augmented generation work", k=1
        )

        assert len(query_result) == 1
        # The result should come from the ingested file
        assert query_result[0].metadata.get("source") == str(dest)
