"""
Context builder module — Step 4 of the RAG pipeline.

Responsibilities:
  - Clean chunk text (strip artefacts, normalise whitespace)
  - Deduplicate near-identical chunks using content fingerprinting (MD5)
  - Order chunks by rerank/retrieval score (highest first)
  - Enforce a token budget — trim to fit within the LLM context window
  - Format the final context string ready for injection into the LLM prompt

Design patterns used:
  - Pipeline: clean → dedup → sort → trim → format applied in sequence
  - Config:   ContextBuilderConfig externalises the token budget and format
"""

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Optional

from .retriever import RetrievedChunk

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class ContextConfig:
    """Configuration for the context building step."""
    token_budget: int = 3000      # Max tokens allowed for the context block
    chars_per_token: float = 4.0  # Approximate characters per token (safe estimate)
    include_source: bool = True   # Whether to include source citations in context


# ── Service ────────────────────────────────────────────────────────────────────

class ContextBuilder:
    """
    Transforms a list of ranked chunks into a clean, token-budgeted context string.

    Processing order: clean → deduplicate → sort by score → trim to budget → format

    Usage:
        builder = ContextBuilder(ContextConfig())
        context = builder.build(query="what is RAG?", chunks=reranked_chunks)
    """

    def __init__(self, config: Optional[ContextConfig] = None) -> None:
        self._config = config or ContextConfig()

    # ── Public interface ───────────────────────────────────────────────────────

    def build(self, chunks: list[RetrievedChunk]) -> str:
        """
        Build a formatted context string from the ranked chunks.

        Args:
            chunks: RetrievedChunk objects from the reranker (sorted by score).

        Returns:
            Formatted context string ready to inject into the LLM prompt.
        """
        logger.info("─" * 60)
        logger.info("STEP 4/7  BUILD CONTEXT")
        logger.info(f"  Input : {len(chunks)} chunk(s)  |  budget={self._config.token_budget} tokens")

        if not chunks:
            logger.warning("ContextBuilder received 0 chunks — returning empty context")
            return ""

        # Step 1: Clean each chunk's text
        cleaned = self._clean_chunks(chunks)

        # Step 2: Deduplicate near-identical chunks
        deduped = self._deduplicate(cleaned)
        if len(deduped) < len(cleaned):
            logger.info(f"  Dedup : {len(cleaned) - len(deduped)} duplicate(s) removed")

        # Step 3: Sort by score descending (reranker already sorted, but be defensive)
        sorted_chunks = sorted(deduped, key=lambda c: c.score, reverse=True)

        # Step 4: Trim to token budget
        trimmed = self._trim_to_budget(sorted_chunks)
        if len(trimmed) < len(sorted_chunks):
            logger.info(
                f"  Trim  : kept {len(trimmed)}/{len(sorted_chunks)} chunk(s) within token budget"
            )

        # Step 5: Format into a single string
        context = self._format(trimmed)

        estimated_tokens = int(len(context) / self._config.chars_per_token)
        logger.info(
            f"STEP 4 DONE  context={len(context):,} chars  "
            f"~{estimated_tokens} tokens  |  {len(trimmed)} chunk(s)"
        )
        return context

    # ── Internal steps ─────────────────────────────────────────────────────────

    def _clean_chunks(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Strip whitespace artefacts and normalise text in each chunk."""
        cleaned = []
        for chunk in chunks:
            raw = chunk.document.page_content
            # Collapse multiple newlines to a single newline
            text = re.sub(r"\n{3,}", "\n\n", raw)
            # Collapse multiple spaces to single space
            text = re.sub(r" {2,}", " ", text)
            text = text.strip()
            if text:
                chunk.document.page_content = text
                cleaned.append(chunk)
        return cleaned

    def _deduplicate(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """
        Remove near-duplicate chunks using MD5 fingerprinting.

        Two chunks are considered duplicates if the first 200 normalised
        characters of their content hash to the same MD5 value.
        """
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            # Fingerprint: first 200 chars, lowercased, whitespace collapsed
            text = chunk.document.page_content.lower()
            text = re.sub(r"\s+", " ", text)[:200]
            fingerprint = hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                unique.append(chunk)
        return unique

    def _trim_to_budget(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep chunks until the token budget is exhausted."""
        char_budget = int(self._config.token_budget * self._config.chars_per_token)
        total_chars = 0
        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            chunk_len = len(chunk.document.page_content)
            if total_chars + chunk_len > char_budget:
                break
            kept.append(chunk)
            total_chars += chunk_len
        return kept or chunks[:1]  # Always keep at least one chunk

    def _format(self, chunks: list[RetrievedChunk]) -> str:
        """
        Format chunks into a numbered context block.

        Each chunk is prefixed with its rank and optionally its source file,
        making it easy for the LLM to cite specific passages.
        """
        parts: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.document.metadata.get("source", "unknown")
            # Use only the filename, not the full path
            source_name = source.split("/")[-1].split("\\")[-1] if source else "unknown"
            header = f"[{i}]" + (f" (source: {source_name})" if self._config.include_source else "")
            parts.append(f"{header}\n{chunk.document.page_content}")

        return "\n\n---\n\n".join(parts)
