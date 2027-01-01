"""Diversity-aware, threshold-filtered BM25 retriever for PIXIR Search.

Retrieval feasibility note (Day 31 · Hour 3):
    - **v1 baseline (shipped here):** pure-Python Okapi BM25 over SQLite inverted
      index — zero external dependencies, deterministic, sub-millisecond on small
      curated corpora, zero GPU/RAM overhead.
    - **Future hybrid experiment (post-v1 / Phase 9):** pairing BM25 with a tiny
      dense embedding model (e.g. `bge-micro` / Cloudflare Vectorize free tier)
      could improve paraphrase recall when query keywords differ from page wording.
      Keep BM25 as the reproducible baseline before benchmarking hybrid reranking.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from pixir.search.chunker import Chunk
from pixir.search.index import BM25Index
from pixir.search.query_processor import process_query


@dataclass(frozen=True)
class RetrievalConfig:
    """Filtering and diversity constraints for retrieval results."""

    top_k: int = 3
    candidate_pool: int = 20
    min_score: float = 0.25
    max_per_url: int = 1

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self.candidate_pool < self.top_k:
            raise ValueError("candidate_pool must be >= top_k.")
        if self.min_score < 0.0:
            raise ValueError("min_score must be >= 0.0.")
        if self.max_per_url < 1:
            raise ValueError("max_per_url must be >= 1.")


@dataclass(frozen=True)
class RetrievedPassage:
    """Ranked passage ready for token-budgeted context injection and citation."""

    chunk: Chunk
    score: float


def _snippet_fp(text: str) -> str:
    return hashlib.blake2b(" ".join(text.lower().split()).encode("utf-8"), digest_size=8).hexdigest()


class Retriever:
    """BM25 retriever with min-score threshold, snippet dedup, and per-URL diversity cap."""

    def __init__(self, index: BM25Index, cfg: RetrievalConfig | None = None) -> None:
        self.index = index
        self.cfg = cfg if cfg is not None else RetrievalConfig()

    def retrieve(self, raw_query: str) -> list[RetrievedPassage]:
        """Return up to ``cfg.top_k`` relevant, deduplicated, URL-diverse passages."""
        if len(self.index) == 0:
            return []
        pq = process_query(raw_query)
        if not pq.keywords:
            return []

        candidates = self.index.search_tokens(pq.keywords, top_k=self.cfg.candidate_pool)
        per_url_counts: dict[str, int] = {}
        seen_text: set[str] = set()
        selected: list[RetrievedPassage] = []

        for hit in candidates:
            if hit.score < self.cfg.min_score:
                continue
            url = hit.chunk.url
            if per_url_counts.get(url, 0) >= self.cfg.max_per_url:
                continue
            fp = _snippet_fp(hit.chunk.text)
            if fp in seen_text:
                continue
            seen_text.add(fp)
            per_url_counts[url] = per_url_counts.get(url, 0) + 1
            selected.append(RetrievedPassage(chunk=hit.chunk, score=hit.score))
            if len(selected) >= self.cfg.top_k:
                break
        return selected
