"""
Pipeline orchestrator — ties all steps together into a single run() call.

Responsibilities:
  - Accept a PipelineConfig and instantiate all service classes
  - Execute steps sequentially: load → chunk → embed+store
  - Manage the manifest file (ingested_files.json) for incremental ingestion
  - Accumulate results in a PipelineResult dataclass passed between steps
  - Expose a single run(rebuild=False) entry point for main.py and tests

Step summary:
  Step 1 (load):          DirectoryLoader filters new/changed files via MD5 manifest
  Step 2 (chunk):         DocumentChunker splits docs using file-type-aware strategies
  Step 3+4 (embed+store): VectorDBFactory embeds and stores chunks in batched ops
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from .base_loader import DirectoryLoader
from .chunk_strategies import ChunkConfig, DocumentChunker
from .embedding_service import EmbeddingConfig, EmbeddingService
from .vectordb_factory import VectorDBFactory, VectorStoreBackend

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "ingested_files.json"


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """
    Top-level configuration — aggregates all component configs.
    Injected into IngestionPipeline at construction; no magic constants elsewhere.
    """
    data_dir: str                                                    # Source documents
    store_path: str                                                  # Chroma collection + manifest
    chunk_config: ChunkConfig = field(default_factory=ChunkConfig)
    embedding_config: EmbeddingConfig = field(default_factory=EmbeddingConfig)


# ── Result accumulator ─────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """
    Accumulates outputs as the pipeline progresses through each step.
    Passed by reference between step methods; updated in-place.
    """
    data_dir: str
    documents: List[Document] = field(default_factory=list)   # Raw loaded docs
    chunks: List[Document] = field(default_factory=list)       # Post-chunking
    vector_store: Optional[VectorStoreBackend] = None          # Populated after store
    errors: List[str] = field(default_factory=list)            # Non-fatal errors
    files_ingested: int = 0                                    # New/changed files processed
    files_skipped: int = 0                                     # Unchanged files skipped


# ── Pipeline ───────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """
    Orchestrates the full RAG ingestion pipeline.

    Usage:
        config = PipelineConfig(data_dir="data/", store_path="vector_store/")
        result = IngestionPipeline(config).run()
    """

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        # Instantiate service classes once; they are stateless and reusable
        self._directory_loader = DirectoryLoader()
        self._chunker = DocumentChunker(config.chunk_config)
        self._embedding_service = EmbeddingService(config.embedding_config)

    # ── Public entry point ─────────────────────────────────────────────────────

    def run(self, rebuild: bool = False) -> PipelineResult:
        """
        Execute the full pipeline and return a PipelineResult summary.

        Args:
            rebuild: When True, ignore the existing index and manifest and
                     process all files from scratch.

        Returns:
            PipelineResult with populated fields and any non-fatal errors.
        """
        logger.info("=" * 60)
        logger.info("RAG Ingestion Pipeline — starting")
        logger.info(f"  data_dir  : {self._config.data_dir}")
        logger.info(f"  store_path: {self._config.store_path}")
        logger.info(f"  rebuild   : {rebuild}")
        logger.info("=" * 60)

        result = PipelineResult(data_dir=self._config.data_dir)

        # Load manifest; empty dict on first run or rebuild
        manifest = {} if rebuild else self._load_manifest()

        # Step 1 — Load
        result, new_file_hashes, changed_files = self._load(result, manifest)
        if not result.documents:
            logger.info("No new or changed files to process — pipeline complete")
            return result

        # Step 2 — Chunk
        result = self._chunk(result)
        result.documents = []  # Release raw document memory — chunks are the working set now
        if result.errors:
            # Chunking failure is fatal for this run
            return result

        # Step 3+4 — Embed + Store (merged for memory efficiency)
        result = self._embed_and_store(result, rebuild, changed_files)

        # Update manifest only if no errors occurred
        if not result.errors:
            self._update_manifest(manifest, new_file_hashes)

        logger.info("=" * 60)
        logger.info(
            f"Pipeline complete — {result.files_ingested} file(s) ingested, "
            f"{result.files_skipped} skipped, {len(result.errors)} error(s)"
        )
        logger.info("=" * 60)
        return result

    # ── Step 1: Load ───────────────────────────────────────────────────────────

    def _load(
        self,
        result: PipelineResult,
        manifest: dict[str, str],
    ) -> tuple[PipelineResult, dict[str, str], List[str]]:
        """Load new/changed files from disk, skipping unchanged ones via manifest.

        Returns a 3-tuple: (result, new_file_hashes, changed_files).
        changed_files contains paths that existed in the manifest but have a new hash
        — those vectors must be deleted from the store before re-embedding.
        """
        logger.info("─" * 60)
        logger.info("STEP 1/3  LOAD")
        try:
            # DirectoryLoader returns (documents, new_file_hashes, skipped_count)
            documents, new_file_hashes, skipped = self._directory_loader.load(
                self._config.data_dir, manifest
            )
            result.documents = documents
            result.files_ingested = len(new_file_hashes)
            result.files_skipped = skipped  # Already counted by DirectoryLoader — no second scan

            # Files that were already in the manifest but now have a different hash
            changed_files = [path for path in new_file_hashes if path in manifest]
            if changed_files:
                logger.info(
                    f"  Changed : {len(changed_files)} file(s) will have stale vectors removed"
                )

            logger.info(
                f"STEP 1 DONE  {result.files_ingested} file(s) loaded  |  "
                f"{result.files_skipped} skipped  |  {len(documents)} doc(s) ready for chunking"
            )
        except Exception as exc:
            error_msg = f"Load step failed: {exc}"
            logger.error(error_msg)
            result.errors.append(error_msg)
            return result, {}, []

        return result, new_file_hashes, changed_files

    # ── Step 2: Chunk ──────────────────────────────────────────────────────────

    def _chunk(self, result: PipelineResult) -> PipelineResult:
        """Split documents into chunks using file-type-aware strategies."""
        logger.info("─" * 60)
        logger.info("STEP 2/3  CHUNK")
        try:
            result.chunks = self._chunker.chunk(result.documents)
            logger.info(
                f"STEP 2 DONE  {len(result.chunks)} chunk(s) ready for embedding"
            )
        except Exception as exc:
            error_msg = f"Chunk step failed: {exc}"
            logger.error(error_msg)
            result.errors.append(error_msg)
        return result

    # ── Step 3+4: Embed + Store ────────────────────────────────────────────────

    def _embed_and_store(
        self, result: PipelineResult, rebuild: bool, changed_files: List[str]
    ) -> PipelineResult:
        """Embed chunks and store them; delete stale vectors for changed files first."""
        logger.info("─" * 60)
        logger.info("STEP 3/3  EMBED + STORE")
        logger.info(
            f"  Model : {self._config.embedding_config.model_name}  "
            f"(device={self._config.embedding_config.device})"
        )
        try:
            vector_store = VectorDBFactory.create(
                embedding_service=self._embedding_service,
                store_path=self._config.store_path,
                rebuild=rebuild,
            )
            # Remove stale vectors for changed files before re-embedding them
            if changed_files and not rebuild:
                vector_store.delete_by_source(changed_files)
            vector_store.embed_and_store(
                result.chunks,
                batch_size=self._config.embedding_config.batch_size,
            )
            vector_store.save(self._config.store_path)
            result.vector_store = vector_store
            logger.info(
                f"STEP 3 DONE  index saved to '{self._config.store_path}'"
            )
        except Exception as exc:
            error_msg = f"Embed+store step failed: {exc}"
            logger.error(error_msg)
            result.errors.append(error_msg)
        return result

    # ── Manifest helpers ───────────────────────────────────────────────────────

    def _load_manifest(self) -> dict[str, str]:
        """
        Read ingested_files.json from disk; return {} if the file doesn't exist.

        Raises RuntimeError if the file exists but cannot be parsed — a corrupt
        manifest risks silent re-ingestion of already-processed files, so we
        fail loudly. Use --rebuild to bypass and start fresh.
        """
        manifest_path = Path(self._config.store_path) / MANIFEST_FILENAME
        if not manifest_path.exists():
            return {}
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Manifest file is corrupt and cannot be parsed: {manifest_path}. "
                f"Delete it manually or re-run with --rebuild to start fresh. "
                f"Error: {exc}"
            ) from exc

    def _update_manifest(
        self,
        existing_manifest: dict[str, str],
        new_file_hashes: dict[str, str],
    ) -> None:
        """Merge new file hashes into the manifest and write it back to disk."""
        manifest_path = Path(self._config.store_path) / MANIFEST_FILENAME
        Path(self._config.store_path).mkdir(parents=True, exist_ok=True)
        updated = {**existing_manifest, **new_file_hashes}
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(updated, f, indent=2)
        logger.info(f"Manifest updated — {len(updated)} total file(s) tracked")
