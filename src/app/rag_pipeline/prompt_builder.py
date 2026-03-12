"""
Prompt builder module — Step 5 of the RAG pipeline.

Responsibilities:
  - Assemble the system prompt, user query, and formatted context into messages[]
  - The system prompt instructs the LLM to:
      - Answer only from the provided context
      - Cite sources by their [N] reference numbers
      - Say "I don't have enough information" when context is insufficient
  - Call LLMService to generate the answer
  - Return the answer text and token usage metadata

Design patterns used:
  - Builder: PromptBuilder constructs the messages array step by step
  - Delegation: the actual LLM call is delegated to LLMService
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from .llm_service import LLMConfig, LLMResponse, LLMService

logger = logging.getLogger(__name__)


# ── System prompt template ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise, factual question-answering assistant.

You are given a set of numbered context passages retrieved from a document database.
Your job is to answer the user's question using ONLY the information in those passages.

Rules:
1. Base your answer strictly on the provided context — do not use outside knowledge.
2. Cite your sources using the reference numbers [1], [2], etc. that appear before each passage.
3. If the context does not contain enough information to answer the question, say exactly:
   "I don't have enough information in the provided context to answer this question."
4. Be concise and factual. Avoid speculation.
5. If multiple passages support the answer, cite all relevant ones."""


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class PromptConfig:
    """Configuration for the prompt building step."""
    system_prompt: str = SYSTEM_PROMPT   # Override to customise the assistant persona


# ── Result ─────────────────────────────────────────────────────────────────────

@dataclass
class PromptResult:
    """Output of PromptBuilder.build_and_generate()."""
    answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ── Service ────────────────────────────────────────────────────────────────────

class PromptBuilder:
    """
    Assembles the RAG prompt and calls the LLM to generate the answer.

    Usage:
        builder = PromptBuilder(llm_service=LLMService())
        result = builder.build_and_generate(query="what is RAG?", context="[1] RAG is...")
        print(result.answer)
    """

    def __init__(
        self,
        config: Optional[PromptConfig] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        self._config = config or PromptConfig()
        self._llm_service = llm_service

    def _get_llm(self) -> LLMService:
        if self._llm_service is None:
            self._llm_service = LLMService(LLMConfig())
        return self._llm_service

    # ── Public interface ───────────────────────────────────────────────────────

    def build_and_generate(self, query: str, context: str) -> PromptResult:
        """
        Build the prompt from query + context and call the LLM.

        Args:
            query:   The processed user question.
            context: The formatted context string from ContextBuilder.

        Returns:
            PromptResult with the answer text and token usage.
        """
        logger.info("─" * 60)
        logger.info("STEP 5/7  BUILD PROMPT + GENERATE")

        messages = self._build_messages(query, context)
        logger.info(
            f"  Prompt: system={len(self._config.system_prompt)} chars  "
            f"context={len(context)} chars  query={len(query)} chars"
        )

        response: LLMResponse = self._get_llm().generate_with_messages(messages)

        result = PromptResult(
            answer=response.content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )

        logger.info(
            f"STEP 5 DONE  answer={len(result.answer)} chars  "
            f"tokens: in={result.input_tokens} out={result.output_tokens}"
        )
        return result

    def build_messages(self, query: str, context: str) -> list[dict]:
        """
        Build the messages array without calling the LLM.

        Useful for inspection, testing, and prompt debugging.

        Args:
            query:   The processed user question.
            context: The formatted context string.

        Returns:
            List of {"role": ..., "content": ...} dicts.
        """
        return self._build_messages(query, context)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _build_messages(self, query: str, context: str) -> list[dict]:
        """Assemble the system + user messages array."""
        user_content = (
            f"Context passages:\n\n{context}\n\n"
            f"Question: {query}"
        )
        return [
            {"role": "system", "content": self._config.system_prompt},
            {"role": "user", "content": user_content},
        ]
