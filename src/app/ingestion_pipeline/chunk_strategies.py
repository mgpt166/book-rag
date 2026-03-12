"""
Chunking module — Step 2 of the ingestion pipeline.

Responsibilities:
  - Split loaded Documents into smaller, overlapping segments for embedding
  - Apply file-type-aware strategies:
      PDF / TXT  →  RecursiveCharacterChunkStrategy (character-based splitting)
      CSV        →  RowChunkStrategy (rows are already individual Documents)
  - Propagate metadata from parent documents to all child chunks
  - Add chunk_index to every chunk for downstream traceability

Design patterns used:
  - Strategy:  ChunkStrategy ABC + concrete implementations per file type
  - Selector:  ChunkStrategySelector picks the right strategy from file_type
  - Orchestrator: DocumentChunker groups docs by type and dispatches to selector
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class ChunkConfig:
    """Tunable parameters for the chunking step."""
    chunk_size: int = 1000     # Maximum characters per chunk
    chunk_overlap: int = 200   # Characters shared between consecutive chunks

    def __post_init__(self) -> None:
        """Validate that overlap is strictly less than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )


# ── Abstract strategy ──────────────────────────────────────────────────────────

class ChunkStrategy(ABC):
    """Abstract base — every concrete strategy must implement split()."""

    @abstractmethod
    def split(self, documents: List[Document]) -> List[Document]:
        """Split a list of Documents into chunks and return them."""
        ...


# ── Concrete strategies ────────────────────────────────────────────────────────

class RecursiveCharacterChunkStrategy(ChunkStrategy):
    """
    Default strategy for PDF and plain-text documents.

    Uses LangChain's RecursiveCharacterTextSplitter, which tries to split on
    natural boundaries (paragraphs → sentences → words) before resorting to
    raw character splits. This preserves semantic coherence better than a
    naive fixed-size slice.
    """

    def __init__(self, config: ChunkConfig) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            add_start_index=True,   # Records character offset in metadata
        )

    def split(self, documents: List[Document]) -> List[Document]:
        """Split documents on natural text boundaries."""
        chunks = self._splitter.split_documents(documents)
        logger.debug(f"RecursiveCharacter: {len(documents)} doc(s) → {len(chunks)} chunk(s)")
        return chunks


class RowChunkStrategy(ChunkStrategy):
    """
    Strategy for CSV documents.

    CSVDocumentLoader already produces one Document per row, so no further
    splitting is needed. This strategy is a deliberate pass-through that only
    tags each row with chunk_index for consistency with other strategies.
    """

    def split(self, documents: List[Document]) -> List[Document]:
        """Return CSV rows as-is — CSVLoader already produces one Document per row."""
        logger.debug(f"RowChunk: {len(documents)} row(s) passed through as chunks")
        return documents


# ── Strategy selector ──────────────────────────────────────────────────────────

class ChunkStrategySelector:
    """
    Returns the correct ChunkStrategy for a given file_type string.
    CSV → RowChunkStrategy; everything else → RecursiveCharacterChunkStrategy.
    """

    def __init__(self, config: ChunkConfig) -> None:
        # Instantiate once and reuse — avoids rebuilding splitters per call
        self._recursive = RecursiveCharacterChunkStrategy(config)
        self._row = RowChunkStrategy()

    def get_strategy(self, file_type: str) -> ChunkStrategy:
        """Select and return the strategy for the given file_type."""
        if file_type == "csv":
            return self._row
        return self._recursive


# ── Orchestrator ───────────────────────────────────────────────────────────────

class DocumentChunker:
    """
    Orchestrates chunking across a mixed list of documents.

    Groups documents by their file_type metadata, routes each group to the
    correct strategy via ChunkStrategySelector, then returns a single flat
    list of all chunks.
    """

    def __init__(self, config: ChunkConfig) -> None:
        self._selector = ChunkStrategySelector(config)

    def chunk(self, documents: List[Document]) -> List[Document]:
        """
        Chunk all documents, routing each file-type group to its strategy.

        Args:
            documents: Flat list of LangChain Documents (mixed file types OK).

        Returns:
            Flat list of all chunks across all file types.
        """
        if not documents:
            return []

        # Group documents by file_type; default to 'txt' if metadata is missing
        groups: dict[str, List[Document]] = {}
        for doc in documents:
            file_type = doc.metadata.get("file_type", "txt")
            groups.setdefault(file_type, []).append(doc)

        # Log input breakdown by file type
        type_summary = "  |  ".join(f"{ft}: {len(g)} doc(s)" for ft, g in groups.items())
        logger.info(f"  Input : {len(documents)} doc(s)  [{type_summary}]")

        all_chunks: List[Document] = []
        for file_type, group in groups.items():
            strategy = self._selector.get_strategy(file_type)
            strategy_name = type(strategy).__name__.replace("ChunkStrategy", "")
            chunks = strategy.split(group)
            all_chunks.extend(chunks)
            logger.info(
                f"  {file_type.upper():<4}  strategy={strategy_name:<20}  "
                f"{len(group):>3} doc(s) → {len(chunks):>4} chunk(s)"
            )

        # Assign pipeline-scoped chunk_index here so it is globally unique
        # regardless of how many file types or strategies contributed chunks
        for i, chunk in enumerate(all_chunks):
            chunk.metadata["chunk_index"] = i

        avg_chars = (
            sum(len(c.page_content) for c in all_chunks) // len(all_chunks)
            if all_chunks else 0
        )
        logger.info(
            f"  Output: {len(all_chunks)} chunk(s) total  |  avg size: ~{avg_chars:,} chars"
        )
        return all_chunks
