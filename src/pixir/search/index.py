"""Lightweight zero-cost BM25 inverted index with SQLite persistence for PIXIR Search."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pixir.search.chunker import Chunk

_WORD_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
        "that", "the", "their", "there", "these", "they", "this", "to", "was",
        "were", "will", "with",
    }
)


def tokenize_bm25(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization with optional English stopword removal."""
    toks = _WORD_RE.findall(text.lower())
    if remove_stopwords:
        return [t for t in toks if t not in _STOPWORDS]
    return toks


@dataclass(frozen=True)
class IndexedHit:
    """Single BM25 search hit paired with full chunk metadata."""

    chunk: Chunk
    score: float


class BM25Index:
    """In-memory Okapi BM25 index with incremental upsert/delete and SQLite persistence."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0.0:
            raise ValueError("k1 must be > 0.0.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0.0, 1.0].")
        self.k1 = float(k1)
        self.b = float(b)

        self._chunks: dict[str, Chunk] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)

    def __len__(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: Iterable[Chunk]) -> int:
        """Insert or replace chunks by ``chunk_id``, returning count processed."""
        count = 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                self.delete(chunk.chunk_id)
            tokens = tokenize_bm25(f"{chunk.title} {chunk.text}")
            self._chunks[chunk.chunk_id] = chunk
            self._doc_tokens[chunk.chunk_id] = tokens
            tf = Counter(tokens)
            self._doc_tf[chunk.chunk_id] = tf
            for term in tf:
                self._postings[term].add(chunk.chunk_id)
            count += 1
        return count

    def delete(self, chunk_id: str) -> bool:
        """Remove a single chunk by ``chunk_id``; returns True if it existed."""
        if chunk_id not in self._chunks:
            return False
        tf = self._doc_tf.pop(chunk_id, Counter())
        for term in tf:
            bucket = self._postings.get(term)
            if bucket is not None:
                bucket.discard(chunk_id)
                if not bucket:
                    del self._postings[term]
        self._doc_tokens.pop(chunk_id, None)
        del self._chunks[chunk_id]
        return True

    def delete_by_url(self, url: str) -> int:
        """Remove all chunks belonging to ``url``; returns count deleted."""
        to_remove = [cid for cid, chk in self._chunks.items() if chk.url == url]
        for cid in to_remove:
            self.delete(cid)
        return len(to_remove)

    def search_tokens(self, query_tokens: Sequence[str], *, top_k: int = 5) -> list[IndexedHit]:
        """Rank chunks matching ``query_tokens`` using Okapi BM25."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}.")
        n_docs = len(self._chunks)
        if n_docs == 0 or not query_tokens:
            return []

        avg_dl = sum(len(toks) for toks in self._doc_tokens.values()) / float(n_docs)
        if avg_dl <= 0.0:
            return []

        scores: dict[str, float] = defaultdict(float)
        unique_q = list(dict.fromkeys(t.lower() for t in query_tokens if t.strip()))
        for term in unique_q:
            matching_ids = self._postings.get(term)
            if not matching_ids:
                continue
            df = len(matching_ids)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for cid in matching_ids:
                tf = self._doc_tf[cid][term]
                dl = len(self._doc_tokens[cid])
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[cid] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        return [IndexedHit(chunk=self._chunks[cid], score=float(score)) for cid, score in ranked]

    def search(self, query: str, *, top_k: int = 5) -> list[IndexedHit]:
        """Tokenize ``query`` and return top-k BM25 hits."""
        return self.search_tokens(tokenize_bm25(query), top_k=top_k)

    def save_sqlite(self, db_path: str | Path) -> Path:
        """Persist all indexed chunks and BM25 parameters to a local SQLite file."""
        dest = Path(db_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(dest))
        try:
            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        url TEXT NOT NULL,
                        title TEXT NOT NULL,
                        fetched_at_utc TEXT NOT NULL,
                        text TEXT NOT NULL,
                        token_count INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL
                    )
                    """
                )
                conn.execute("DELETE FROM chunks")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('k1', ?)", (str(self.k1),))
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('b', ?)", (str(self.b),))
                conn.executemany(
                    "INSERT INTO chunks(chunk_id, url, title, fetched_at_utc, text, token_count, chunk_index) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (c.chunk_id, c.url, c.title, c.fetched_at_utc, c.text, c.token_count, c.chunk_index)
                        for c in self._chunks.values()
                    ],
                )
        finally:
            conn.close()
        return dest

    @classmethod
    def load_sqlite(cls, db_path: str | Path) -> BM25Index:
        """Load a persisted SQLite BM25 index back into memory."""
        path = Path(db_path)
        if not path.is_file():
            raise FileNotFoundError(f"BM25 index not found: {path}")
        conn = sqlite3.connect(str(path))
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            index = cls(k1=float(meta.get("k1", 1.5)), b=float(meta.get("b", 0.75)))
            rows = conn.execute(
                "SELECT chunk_id, url, title, fetched_at_utc, text, token_count, chunk_index FROM chunks"
            ).fetchall()
            chunks = [
                Chunk(
                    chunk_id=r[0],
                    url=r[1],
                    title=r[2],
                    fetched_at_utc=r[3],
                    text=r[4],
                    token_count=int(r[5]),
                    chunk_index=int(r[6]),
                )
                for r in rows
            ]
            index.upsert(chunks)
            return index
        finally:
            conn.close()
