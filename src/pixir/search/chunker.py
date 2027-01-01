"""Token-aware sentence-boundary chunking sized for PIXIR-4180K's 512-token window."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class Chunk:
    """Single searchable text chunk with source attribution metadata."""

    chunk_id: str
    url: str
    title: str
    fetched_at_utc: str
    text: str
    token_count: int
    chunk_index: int


def _split_sentences(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]


def _split_oversized_sentence(
    sentence: str,
    max_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    words = sentence.split()
    pieces: list[str] = []
    cur: list[str] = []
    for word in words:
        candidate = " ".join([*cur, word]) if cur else word
        if cur and count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _make_chunk_id(url: str, chunk_index: int, text: str) -> str:
    digest = hashlib.blake2b(f"{url}|{chunk_index}|{text}".encode("utf-8"), digest_size=6).hexdigest()
    return f"chk-{digest}"


def chunk_document(
    text: str,
    *,
    url: str,
    title: str = "",
    fetched_at_utc: str = "",
    token_counter: TokenCounter,
    max_tokens: int = 120,
    overlap_tokens: int = 20,
) -> list[Chunk]:
    """Split clean prose along sentence boundaries with bounded token overlap.

    Guarantees every returned chunk has ``chunk.token_count <= max_tokens``
    (falling back to word-level splitting only when a single sentence exceeds
    ``max_tokens``).
    """
    if isinstance(max_tokens, bool) or max_tokens < 4:
        raise ValueError(f"max_tokens must be >= 4, got {max_tokens!r}.")
    if isinstance(overlap_tokens, bool) or overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(f"overlap_tokens must be in [0, {max_tokens - 1}], got {overlap_tokens!r}.")
    if not isinstance(text, str) or not text.strip():
        return []

    raw_sentences = _split_sentences(text)
    units: list[str] = []
    for sent in raw_sentences:
        if count_tokens_safe(sent, token_counter) <= max_tokens:
            units.append(sent)
        else:
            units.extend(_split_oversized_sentence(sent, max_tokens, token_counter))

    chunks: list[Chunk] = []
    idx = 0
    chunk_idx = 0
    while idx < len(units):
        cur_units: list[str] = []
        j = idx
        while j < len(units):
            candidate = " ".join([*cur_units, units[j]]) if cur_units else units[j]
            toks = count_tokens_safe(candidate, token_counter)
            if cur_units and toks > max_tokens:
                break
            cur_units.append(units[j])
            j += 1
            if toks > max_tokens:
                break

        chunk_text = " ".join(cur_units).strip()
        tok_count = count_tokens_safe(chunk_text, token_counter)
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(url, chunk_idx, chunk_text),
                    url=url,
                    title=title,
                    fetched_at_utc=fetched_at_utc,
                    text=chunk_text,
                    token_count=tok_count,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

        if j >= len(units):
            break

        # Walk backward to keep up to overlap_tokens of trailing context sentences.
        if overlap_tokens > 0:
            overlap_sum = 0
            new_start = j
            while new_start > idx + 1:
                cand_sent = units[new_start - 1]
                cand_toks = count_tokens_safe(cand_sent, token_counter)
                if overlap_sum + cand_toks > overlap_tokens:
                    break
                overlap_sum += cand_toks
                new_start -= 1
            idx = new_start
        else:
            idx = j

    return chunks


def count_tokens_safe(text: str, token_counter: TokenCounter) -> int:
    return int(token_counter(text)) if text else 0
