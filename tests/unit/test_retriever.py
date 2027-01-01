"""Unit tests for Phase 6 Day 31 query processing and BM25 diversity retriever."""

from __future__ import annotations

from pixir.search.chunker import chunk_document
from pixir.search.index import BM25Index
from pixir.search.query_processor import process_query
from pixir.search.retriever import RetrievalConfig, Retriever


def _wtok(text: str) -> int:
    return len(text.split())


def test_query_processor_cleanup_keywords_and_intent() -> None:
    pq = process_query("Please can you explain how solar panels work?")
    assert pq.needs_web_search is True
    assert "solar" in pq.keywords and "panels" in pq.keywords
    assert "please" not in pq.keywords

    gram = process_query("Fix the grammar: i has a apple")
    assert gram.needs_web_search is False

    empty = process_query("   ")
    assert empty.keywords == () and empty.needs_web_search is False


def test_retriever_ranking_threshold_url_diversity_and_empty_index() -> None:
    idx = BM25Index()
    retriever = Retriever(idx, RetrievalConfig(top_k=2, candidate_pool=10, min_score=0.2, max_per_url=1))
    assert retriever.retrieve("solar panels") == []

    # Add two distinct chunks from SAME URL + one from second URL + one unrelated.
    c1 = chunk_document("Solar panels convert sunlight directly into clean electricity.", url="https://a.example/solar", title="Solar A", token_counter=_wtok, max_tokens=40)
    c2 = chunk_document("Rooftop solar panels reduce monthly electricity bills significantly.", url="https://a.example/solar", title="Solar A2", token_counter=_wtok, max_tokens=40)
    c3 = chunk_document("Solar electricity storage relies on lithium batteries at night.", url="https://b.example/storage", title="Solar Storage", token_counter=_wtok, max_tokens=40)
    c4 = chunk_document("Sourdough bread baking uses flour, water, salt, and starter.", url="https://c.example/bread", title="Bread", token_counter=_wtok, max_tokens=40)
    idx.upsert(c1 + c2 + c3 + c4)

    hits = retriever.retrieve("How do solar panels produce electricity?")
    assert len(hits) == 2
    urls = [h.chunk.url for h in hits]
    # Diversity cap max_per_url=1 guarantees two distinct URLs, never bread!
    assert len(set(urls)) == 2
    assert "https://c.example/bread" not in urls

    # High score threshold filters weak/junk hits cleanly.
    strict = Retriever(idx, RetrievalConfig(top_k=3, candidate_pool=10, min_score=999.0))
    assert strict.retrieve("solar panels") == []
