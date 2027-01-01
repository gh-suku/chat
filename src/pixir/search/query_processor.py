"""Model-independent query cleanup, keyword extraction, and search-intent detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pixir.search.index import tokenize_bm25

_FILLER_PREFIX_RE = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|would you\s+|tell me\s+|hey\s+|hi\s+|pixir\s+)+",
    re.IGNORECASE,
)
_NO_SEARCH_HINTS = (
    "fix the grammar",
    "fix grammar",
    "correct the grammar",
    "proofread",
    "rewrite",
    "rephrase",
    "paraphrase",
    "simplify this sentence",
    "make this more polite",
    "make it more formal",
    "draft an email",
    "write a thank-you note",
)
_SEARCH_INTENT_HINTS = (
    "what is",
    "what are",
    "who is",
    "who was",
    "when did",
    "when is",
    "where is",
    "how does",
    "how do",
    "why does",
    "why is",
    "latest",
    "today",
    "current",
    "news",
    "define",
    "explain",
)


@dataclass(frozen=True)
class ProcessedQuery:
    """Normalized query representation produced outside the 4.18M model."""

    raw_query: str
    cleaned_query: str
    keywords: tuple[str, ...]
    needs_web_search: bool


def process_query(raw_query: str) -> ProcessedQuery:
    """Strip conversational filler, extract BM25 keywords, and classify search intent."""
    if not isinstance(raw_query, str) or not raw_query.strip():
        return ProcessedQuery("", "", (), False)

    stripped = " ".join(raw_query.strip().split())
    cleaned = _FILLER_PREFIX_RE.sub("", stripped).strip(" ?!.,;:")
    keywords_raw = tokenize_bm25(cleaned or stripped, remove_stopwords=True)
    # Keep order, deduplicate keywords cleanly.
    keywords = tuple(dict.fromkeys(keywords_raw))

    lower = stripped.lower()
    if any(hint in lower for hint in _NO_SEARCH_HINTS):
        needs_search = False
    elif any(hint in lower for hint in _SEARCH_INTENT_HINTS):
        needs_search = True
    else:
        needs_search = len(keywords) >= 2 and "?" in stripped

    return ProcessedQuery(
        raw_query=stripped,
        cleaned_query=cleaned or stripped,
        keywords=keywords,
        needs_web_search=needs_search,
    )
