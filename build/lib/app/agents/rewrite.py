"""Rewrite a query that found no usable evidence, within the graph's retry budget."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Protocol

_FILLER = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "please",
        "tell", "that", "the", "this", "to", "was", "we", "were", "what", "when", "where", "which",
        "who", "whom", "why", "will", "with", "would", "you", "your", "about", "any", "there",
        "their",
    }
)


class QueryRewriter(Protocol):
    name: str

    def rewrite(self, original: str, failed: str, attempt: int) -> str: ...


def keywords(text: str) -> list[str]:
    seen: list[str] = []
    for word in re.findall(r"[\w'-]+", text.lower()):
        if word not in _FILLER and word not in seen:
            seen.append(word)
    return seen


class RuleBasedRewriter:
    """Deterministic baseline.

    Attempt 1 strips the question down to its content words, which suits keyword search.
    Each later attempt drops the trailing qualifier, broadening the query step by step, but
    never below two words.
    """

    name = "rules"

    def rewrite(self, original: str, failed: str, attempt: int) -> str:
        if attempt < 1:
            raise ValueError("attempt starts at 1")
        terms = keywords(original)
        if not terms:
            return original.strip()
        keep = max(min(2, len(terms)), len(terms) - (attempt - 1))
        return " ".join(terms[:keep])


LLM_REWRITE_PROMPT = (
    "The search query below found no relevant passages. Write one better search query for the "
    "same question: use specific terms and synonyms, no explanation, one line only.\n\n"
    "Original question: {original}\nFailed query: {failed}\nAttempt: {attempt}\n\nNew query:"
)


class LLMRewriter:
    """Rewrite with any completion function, falling back to the rules on a bad reply."""

    name = "llm"

    def __init__(
        self,
        complete: Callable[[str], str],
        fallback: QueryRewriter | None = None,
        *,
        max_chars: int = 300,
    ) -> None:
        self.complete = complete
        self.fallback = fallback or RuleBasedRewriter()
        self.max_chars = max_chars

    def rewrite(self, original: str, failed: str, attempt: int) -> str:
        try:
            reply = self.complete(
                LLM_REWRITE_PROMPT.format(original=original, failed=failed, attempt=attempt)
            )
        except Exception:  # noqa: BLE001 - any client failure falls back to the rules
            return self.fallback.rewrite(original, failed, attempt)
        lines = [line.strip().strip('"') for line in (reply or "").splitlines() if line.strip()]
        candidate = lines[0] if lines else ""
        if not candidate or len(candidate) > self.max_chars or candidate.lower() == failed.lower():
            return self.fallback.rewrite(original, failed, attempt)
        return candidate


def make_rewrite_node(rewriter: QueryRewriter):
    """Graph node: write the next query. The workflow spends the retry around this node."""

    def rewrite_node(state: dict[str, Any]) -> dict[str, Any]:
        attempt = state.get("retries", 0) + 1
        new_query = rewriter.rewrite(state["query"], state["active_query"], attempt)
        return {"active_query": new_query}

    return rewrite_node
