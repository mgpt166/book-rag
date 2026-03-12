"""
Document loading module — Step 1 of the ingestion pipeline.

Responsibilities:
  - Compute MD5 hashes of files for change detection
  - Filter files already present in the manifest (unchanged = skip)
  - Dispatch each file to the correct loader based on its extension
  - Return a flat list of LangChain Document objects with rich metadata

Design patterns used:
  - Strategy: each file type has its own DocumentLoader subclass
  - Factory:  LoaderFactory maps extensions to loader classes
  - Open/Closed: new formats are added via LoaderFactory.register(), not by
                 editing existing code
"""

import hashlib
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader

logger = logging.getLogger(__name__)

# File extensions this pipeline supports out of the box
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".csv"})


# ── Utilities ──────────────────────────────────────────────────────────────────

def compute_md5(file_path: Path) -> str:
    """Compute the MD5 hash of a file's raw bytes for change detection."""
    # usedforsecurity=False: MD5 here is for change detection, not cryptography
    hasher = hashlib.md5(usedforsecurity=False)
    with open(file_path, "rb") as f:
        # Read in 8 KB blocks to keep memory usage constant for large files
        for block in iter(lambda: f.read(8192), b""):
            hasher.update(block)
    return hasher.hexdigest()


# ── Abstract base loader ───────────────────────────────────────────────────────

class DocumentLoader(ABC):
    """Abstract base class — every concrete loader must implement load()."""

    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    @abstractmethod
    def load(self) -> List[Document]:
        """Load the file and return a list of LangChain Document objects."""
        ...


# ── Concrete loaders ───────────────────────────────────────────────────────────

class PDFDocumentLoader(DocumentLoader):
    """Loads PDF files; PyPDFLoader produces one Document per page."""

    def load(self) -> List[Document]:
        loader = PyPDFLoader(str(self.file_path))
        docs = loader.load()
        # Tag every page with file_type for downstream strategy selection
        for doc in docs:
            doc.metadata["file_type"] = "pdf"
        logger.debug(f"PDF: loaded {len(docs)} page(s) from {self.file_path.name}")
        return docs


class TextDocumentLoader(DocumentLoader):
    """Loads plain-text files as a single Document."""

    # Encoding fallback chain: try UTF-8 first; latin-1 accepts any byte sequence
    _ENCODINGS = ("utf-8", "latin-1")

    def load(self) -> List[Document]:
        last_exc: Exception = RuntimeError("No encodings tried")
        for encoding in self._ENCODINGS:
            try:
                loader = TextLoader(str(self.file_path), encoding=encoding)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["file_type"] = "txt"
                logger.debug(
                    f"TXT: loaded {len(docs)} document(s) from "
                    f"{self.file_path.name} (encoding={encoding})"
                )
                return docs
            except UnicodeDecodeError as exc:
                logger.debug(f"TXT: '{encoding}' decode failed for {self.file_path.name}, trying next")
                last_exc = exc
        raise RuntimeError(
            f"Could not decode '{self.file_path.name}' with any encoding: {last_exc}"
        )


class CSVDocumentLoader(DocumentLoader):
    """Loads CSV files; CSVLoader produces one Document per row."""

    def load(self) -> List[Document]:
        loader = CSVLoader(str(self.file_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata["file_type"] = "csv"
        logger.debug(f"CSV: loaded {len(docs)} row(s) from {self.file_path.name}")
        return docs


# ── Factory ────────────────────────────────────────────────────────────────────

class LoaderFactory:
    """
    Maps file extensions to DocumentLoader classes.
    New formats can be added with LoaderFactory.register() without touching
    any other code (Open/Closed Principle).
    """

    _registry: dict[str, type[DocumentLoader]] = {
        ".pdf": PDFDocumentLoader,
        ".txt": TextDocumentLoader,
        ".csv": CSVDocumentLoader,
    }

    @classmethod
    def get_loader(cls, file_path: Path) -> DocumentLoader:
        """Return the correct loader instance for the given file path."""
        ext = file_path.suffix.lower()
        loader_class = cls._registry.get(ext)
        if loader_class is None:
            raise ValueError(
                f"Unsupported file type '{ext}' for file '{file_path.name}'. "
                f"Supported: {sorted(cls._registry)}"
            )
        return loader_class(file_path)

    @classmethod
    def register(cls, extension: str, loader_class: type[DocumentLoader]) -> None:
        """Register a loader for a new extension (e.g. '.docx')."""
        cls._registry[extension.lower()] = loader_class


# ── Directory scanner ──────────────────────────────────────────────────────────

class DirectoryLoader:
    """
    Scans a data directory recursively, filters files using MD5 manifest,
    and loads only new or changed files into LangChain Documents.
    """

    def load(
        self,
        data_dir: str,
        manifest: dict[str, str],
    ) -> tuple[List[Document], dict[str, str], int]:
        """
        Load all new or changed files from data_dir.

        Args:
            data_dir:  Path to the directory containing raw documents.
            manifest:  Existing manifest {absolute_file_path: md5_hash}.
                       Files whose hash matches the manifest are skipped.

        Returns:
            Tuple of:
              - documents:       Flat list of LangChain Documents for new/changed files.
              - new_file_hashes: {file_path: md5} for files processed this run.
                                 Used by the pipeline to update the manifest.
              - skipped_count:   Number of files skipped (content unchanged).
        """
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        documents: List[Document] = []
        new_file_hashes: dict[str, str] = {}
        skipped = 0

        # Collect all supported files (sorted for deterministic order)
        all_files = sorted(
            f for f in data_path.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        logger.info(f"  Input : '{data_dir}'  scanning for {sorted(SUPPORTED_EXTENSIONS)}")
        logger.info(f"  Found : {len(all_files)} supported file(s)  |  {len(manifest)} already in manifest")

        for file_path in all_files:
            file_key = str(file_path)
            current_hash = compute_md5(file_path)

            # Skip if file content is identical to what was previously ingested
            if manifest.get(file_key) == current_hash:
                logger.info(f"  SKIP    {file_path.name}  (unchanged)")
                skipped += 1
                continue

            # Load the file — errors are caught so one bad file doesn't stop the run
            try:
                loader = LoaderFactory.get_loader(file_path)
                docs = loader.load()
                total_chars = sum(len(d.page_content) for d in docs)
                file_type = file_path.suffix.lstrip(".").upper()
                documents.extend(docs)
                new_file_hashes[file_key] = current_hash
                logger.info(
                    f"  LOAD    {file_path.name:<40} {file_type:>4}  "
                    f"{len(docs):>3} doc(s)  {total_chars:>8,} chars"
                )
            except Exception as exc:
                logger.error(f"  ERROR   '{file_path.name}': {exc}")
                # Non-fatal: pipeline continues with remaining files

        total_chars_all = sum(len(d.page_content) for d in documents)
        logger.info(
            f"  Output: {len(documents)} doc(s) from {len(new_file_hashes)} file(s)  |  "
            f"{skipped} skipped  |  {total_chars_all:,} total chars"
        )
        return documents, new_file_hashes, skipped
