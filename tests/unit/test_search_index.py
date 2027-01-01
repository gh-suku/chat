"""Unit tests for Phase 6 Day 30 token-aware chunking and BM25 SQLite index."""

from __future__ import annotations

from pathlib import Path

import pytest

from pixir.search.chunker import chunk_document
from pixir.search.index import BM25Index


def _word_tok_count(text: str) -> int:
    return len(text.split())


def test_chunker_respects_max_tokens_overlap_and_metadata() -> None:
    prose = (
        "Solar panels turn sunlight into electricity using silicon cells. "
        "Photons knock electrons loose to create direct electrical current. "
        "Inverters then convert direct current into alternating current for homes. "
        "Batteries store surplus daytime power for use during the night. "
        "Regular cleaning keeps rooftop panels operating at peak efficiency."
    )
    chunks = chunk_document(
        prose,
        url="https://example.com/solar",
        title="Solar Basics",
        fetched_at_utc="2027-01-01T00:00:00+00:00",
        token_counter=_word_tok_count,
        max_tokens=22,
        overlap_tokens=10,
    )
    assert len(chunks) >= 3
    for chk in chunks:
        assert chk.token_count <= 22
        assert chk.url == "https://example.com/solar"
        assert chk.title == "Solar Basics"
        assert chk.fetched_at_utc == "2027-01-01T00:00:00+00:00"
        assert chk.chunk_id.startswith("chk-")

    # Verify consecutive chunks share overlapping sentence content.
    assert any(s in chunks[1].text for s in chunks[0].text.split(". ") if len(s) > 10)

    # Oversized single sentence splits cleanly by word without exceeding max_tokens.
    huge_sent = " ".join(["token"] * 50)
    split_chunks = chunk_document(
        huge_sent,
        url="https://example.com/long",
        token_counter=_word_tok_count,
        max_tokens=12,
        overlap_tokens=0,
    )
    assert all(c.token_count <= 12 for c in split_chunks)


def test_bm25_ranking_upsert_delete_and_sqlite_roundtrip(tmp_path: Path) -> None:
    solar = chunk_document(
        "Photovoltaic solar panels convert sunlight into renewable electricity.",
        url="https://example.com/solar",
        title="Solar Energy",
        token_counter=_word_tok_count,
        max_tokens=40,
    )
    ocean = chunk_document(
        "Deep ocean currents circulate warm and cold water around Earth.",
        url="https://example.com/ocean",
        title="Ocean Currents",
        token_counter=_word_tok_count,
        max_tokens=40,
    )

    idx = BM25Index()
    assert idx.search("solar") == []  # Empty index returns []
    idx.upsert(solar + ocean)
    assert len(idx) == 2

    hits = idx.search("How do solar panels generate electricity?", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk.url == "https://example.com/solar"
    assert hits[0].score > 0.0

    # Persistence round-trip
    db_file = tmp_path / "search_index.sqlite"
    idx.save_sqlite(db_file)
    reloaded = BM25Index.load_sqlite(db_file)
    assert len(reloaded) == 2
    reloaded_hits = reloaded.search("ocean currents", top_k=1)
    assert reloaded_hits[0].chunk.url == "https://example.com/ocean"

    # Incremental delete by URL
    assert reloaded.delete_by_url("https://example.com/ocean") == 1
    assert len(reloaded) == 1
    assert reloaded.search("ocean currents") == []

    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_document("a b c", url="u", token_counter=_word_tok_count, max_tokens=5, overlap_tokens=5)
