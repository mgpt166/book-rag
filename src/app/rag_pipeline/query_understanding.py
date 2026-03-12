"""
Query understanding module — Step 1 of the RAG pipeline.

Responsibilities:
  - Clean raw user queries (whitespace, normalisation)
  - Rewrite queries into retrieval-optimised form using the LLM
  - Expose a QueryProcessor class with a single process() entry point

Design patterns used:
  - Service: QueryProcessor encapsulates both operations behind a clean API
  - Strategy: clean and rewrite are separate, independently testable functions
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from .llm_service import LLMConfig, LLMService

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class QueryConfig:
    """Configuration for query understanding."""
    enable_rewrite: bool = True      # Set False to skip LLM rewrite (faster, cheaper)
    max_query_length: int = 500      # Truncate queries longer than this


# ── Result ─────────────────────────────────────────────────────────────────────

@dataclass
class QueryResult:
    """Output of QueryProcessor.process()."""
    original: str
    cleaned: str
    rewritten: str    # Same as cleaned when enable_rewrite=False


# ── Pure functions ─────────────────────────────────────────────────────────────

def clean_query(query: str) -> str:
    """
    Normalise a raw user query.

    Operations applied in order:
      1. Strip leading/trailing whitespace
      2. Collapse internal whitespace (tabs, newlines, multiple spaces → single space)
      3. Truncate to a safe maximum length

    Args:
        query: Raw user input string.

    Returns:
        Cleaned query string.
    """
    if not query:
        return ""
    # Collapse all whitespace sequences to a single space
    cleaned = re.sub(r"\s+", " ", query.strip())
    return cleaned


def rewrite_query(query: str, llm_service: LLMService) -> str:
    """
    Rewrite a cleaned query into a retrieval-optimised form using the LLM.

    The LLM is instructed to expand the query into a clear, specific, search-
    friendly question that will retrieve the most relevant document chunks.

    Args:
        query:       The cleaned user query.
        llm_service: An initialised LLMService instance.

    Returns:
        Rewritten query string, or the original if the LLM fails.
    """
    prompt = (
        "You are a search query optimiser for a document retrieval system.\n"
        "Rewrite the following user question into a clear, specific, search-friendly query "
        "that will retrieve the most relevant passages from a document database.\n"
        "Rules:\n"
        "  - Expand abbreviations and acronyms where you know them\n"
        "  - Make the query more specific and complete\n"
        "  - Keep the rewritten query to one sentence\n"
        "  - Output ONLY the rewritten query — no explanation, no preamble\n\n"
        f"Original question: {query}\n"
        "Rewritten query:"
    )

    try:
        response = llm_service.generate(prompt)
        rewritten = response.content.strip()
        # Sanity check — if the LLM returned something empty or suspiciously long, fall back
        if not rewritten or len(rewritten) > 1000:
            logger.warning("LLM rewrite returned unusable result — using original query")
            return query
        logger.info(f"Query rewritten: '{query}' -> '{rewritten}'")
        return rewritten
    except Exception as exc:
        logger.warning(f"Query rewrite failed ({exc}) — using original query")
        return query


# ── Service class ──────────────────────────────────────────────────────────────

class QueryProcessor:
    """
    Cleans and optionally rewrites user queries for optimal RAG retrieval.

    Usage:
        processor = QueryProcessor(QueryConfig())
        result = processor.process("what is RAG  and how  does it work?")
        print(result.rewritten)
    """

    def __init__(
        self,
        config: Optional[QueryConfig] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        self._config = config or QueryConfig()
        # LLM service is injected or created on demand — avoids loading on import
        self._llm_service = llm_service

    def _get_llm(self) -> LLMService:
        """Return the injected LLM service or create a default one lazily."""
        if self._llm_service is None:
            self._llm_service = LLMService(LLMConfig())
        return self._llm_service

    def process(self, query: str) -> QueryResult:
        """
        Clean and optionally rewrite the user query.

        Args:
            query: Raw user input.

        Returns:
            QueryResult with original, cleaned, and rewritten fields.
        """
        logger.info("─" * 60)
        logger.info("STEP 1/7  QUERY UNDERSTANDING")
        logger.info(f"  Input : '{query[:100]}{'...' if len(query) > 100 else ''}'")

        cleaned = clean_query(query)

        # Enforce max length after cleaning
        if len(cleaned) > self._config.max_query_length:
            cleaned = cleaned[: self._config.max_query_length]
            logger.warning(f"Query truncated to {self._config.max_query_length} characters")

        if self._config.enable_rewrite:
            rewritten = rewrite_query(cleaned, self._get_llm())
        else:
            rewritten = cleaned

        logger.info(f"  Output: '{rewritten[:100]}{'...' if len(rewritten) > 100 else ''}'")
        logger.info("STEP 1 DONE")

        return QueryResult(original=query, cleaned=cleaned, rewritten=rewritten)
