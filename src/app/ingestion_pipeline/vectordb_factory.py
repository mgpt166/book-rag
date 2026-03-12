"""
Vector database module — Steps 3+4 (embed + store, merged) of the pipeline.

Why merged?
  Embedding all chunks first and storing them afterwards would hold every
  embedding vector in memory simultaneously. Merging the two steps means
  each batch is embedded and written to ChromaDB immediately, keeping memory
  usage proportional to batch_size rather than total dataset size.

Responsibilities:
  - Abstract the vector store behind a VectorStoreBackend interface
  - Embed chunks in configurable batches and store them directly
  - Support deletion of stale vectors by source file path (delete_by_source)
  - Persist the collection to disk after ingestion (Chroma auto-persists)

Backend:
  - ChromaVectorStore: supports delete_by_source for true incremental updates;
                       requires: chromadb langchain-chroma (see pyproject.toml)

Design patterns used:
  - Abstract interface: VectorStoreBackend defines the contract
  - Adapter:           ChromaVectorStore wraps LangChain's Chroma integration
  - Factory:           VectorDBFactory creates the backend from config
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from .embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


# ── Abstract interface ─────────────────────────────────────────────────────────

class VectorStoreBackend(ABC):
    """
    Abstract interface — every backend must implement these three methods.

    Named VectorStoreBackend (not VectorStore) to avoid shadowing
    langchain_community.vectorstores.VectorStore in the same namespace.
    """

    @abstractmethod
    def embed_and_store(self, chunks: List[Document], batch_size: int) -> None:
        """Embed chunks and store vectors in the backend in memory-safe batches."""
        ...

    @abstractmethod
    def save(self, store_path: str) -> None:
        """Persist the index to disk at the given path."""
        ...

    @abstractmethod
    def delete_by_source(self, source_paths: List[str]) -> None:
        """Delete all vectors whose metadata 'source' field matches any of the given paths."""
        ...


# ── Chroma implementation ──────────────────────────────────────────────────────

class ChromaVectorStore(VectorStoreBackend):
    """
    ChromaDB-backed vector store with true incremental update support.

    Chroma stores metadata alongside vectors and supports filtered deletion —
    enabling stale chunks from changed files to be removed before re-embedding,
    without a full --rebuild.

    Chroma auto-persists on every write; save() is intentionally a no-op.
    """

    COLLECTION_NAME = "book_rag"

    def __init__(
        self,
        embeddings: HuggingFaceEmbeddings,
        store_path: str,
        rebuild: bool = False,
    ) -> None:
        from langchain_chroma import Chroma

        if rebuild:
            self._delete_collection(store_path)

        Path(store_path).mkdir(parents=True, exist_ok=True)
        self._vectorstore = Chroma(
            collection_name=self.COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=store_path,
        )
        count = self._vectorstore._collection.count()
        if count > 0:
            logger.info(f"Loaded existing Chroma collection ({count} vectors)")
        else:
            logger.info(f"New Chroma collection created at '{store_path}'")

    @staticmethod
    def _delete_collection(store_path: str) -> None:
        """Delete the existing Chroma collection for a clean rebuild."""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=store_path)
            try:
                client.delete_collection(ChromaVectorStore.COLLECTION_NAME)
                logger.info(f"Rebuild: deleted existing Chroma collection at '{store_path}'")
            except Exception:
                logger.info(f"Rebuild: no existing Chroma collection found at '{store_path}'")
        except ImportError:
            pass

    def embed_and_store(self, chunks: List[Document], batch_size: int = 32) -> None:
        """Embed and store all chunks in batches via Chroma's add_documents."""
        if not chunks:
            logger.warning("embed_and_store called with 0 chunks — nothing to do")
            return

        total_batches = (len(chunks) + batch_size - 1) // batch_size
        logger.info(
            f"  Input : {len(chunks)} chunk(s)  |  batch_size={batch_size}  |  {total_batches} batch(es)"
        )

        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start: batch_start + batch_size]
            batch_num = batch_start // batch_size + 1
            batch_end = min(batch_start + batch_size, len(chunks))
            logger.info(
                f"  Batch {batch_num}/{total_batches}: "
                f"chunks {batch_start + 1}-{batch_end}  -> embedding..."
            )
            self._vectorstore.add_documents(batch)
            logger.info(f"  Batch {batch_num}/{total_batches}: done")

        total = self._vectorstore._collection.count()
        logger.info(f"  Output: {total} vector(s) in collection")

    def save(self, store_path: str) -> None:
        """Chroma auto-persists on every write — this is intentionally a no-op."""
        logger.info(f"Chroma: auto-persisted to '{store_path}'")

    def delete_by_source(self, source_paths: List[str]) -> None:
        """
        Delete all vectors whose metadata 'source' field matches any of the given paths.

        Fetches matching IDs first (using Chroma's where filter), then deletes by ID.
        LangChain loaders set metadata['source'] = str(file_path), which matches
        the path strings stored in the manifest.
        """
        if not source_paths:
            return

        deleted_total = 0
        for source_path in source_paths:
            result = self._vectorstore.get(
                where={"source": source_path},
                include=[],  # only IDs needed — skip fetching text/embeddings
            )
            ids = result.get("ids", [])
            if ids:
                self._vectorstore.delete(ids=ids)
                deleted_total += len(ids)
                logger.info(
                    f"  Deleted {len(ids)} vector(s) for: {Path(source_path).name}"
                )
            else:
                logger.debug(f"  No vectors found for source: '{source_path}'")

        logger.info(
            f"delete_by_source: removed {deleted_total} vector(s) "
            f"across {len(source_paths)} file(s)"
        )


# ── Factory ────────────────────────────────────────────────────────────────────

class VectorDBFactory:
    """Creates and returns a ChromaVectorStore ready for embed_and_store() calls."""

    @classmethod
    def create(
        cls,
        embedding_service: EmbeddingService,
        store_path: str,
        rebuild: bool = False,
    ) -> ChromaVectorStore:
        """
        Instantiate and return a ChromaVectorStore.

        Args:
            embedding_service: Provides the HuggingFace embeddings object.
            store_path:        Directory where the Chroma collection lives on disk.
            rebuild:           If True, delete the existing collection and start fresh.

        Returns:
            A ChromaVectorStore ready for embed_and_store() calls.
        """
        embeddings = embedding_service.get_embeddings()
        return ChromaVectorStore(embeddings=embeddings, store_path=store_path, rebuild=rebuild)
