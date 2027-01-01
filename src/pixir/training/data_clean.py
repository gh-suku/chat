"""Deterministic text cleaning, exact-hash deduplication, and train/val splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pixir.tokenizer.corpus import write_corpus_jsonl
from pixir.tokenizer.normalize import DEFAULT_NORM_FORM, NormForm, normalize_text

_WS_COLLAPSE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CleanConfig:
    """Filtering and splitting parameters for Stage 1 pretraining corpora."""

    min_chars: int = 100
    max_chars: int = 50_000
    min_alpha_ratio: float = 0.55
    norm_form: NormForm = DEFAULT_NORM_FORM
    val_ratio: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.min_chars, bool) or self.min_chars < 1:
            raise ValueError(f"min_chars must be >= 1, got {self.min_chars!r}.")
        if isinstance(self.max_chars, bool) or self.max_chars < self.min_chars:
            raise ValueError(
                f"max_chars ({self.max_chars}) must be >= min_chars ({self.min_chars})."
            )
        if isinstance(self.min_alpha_ratio, bool) or not (0.0 <= self.min_alpha_ratio <= 1.0):
            raise ValueError(
                f"min_alpha_ratio must be in [0.0, 1.0], got {self.min_alpha_ratio!r}."
            )
        if self.norm_form not in {"NFC", "NFKC"}:
            raise ValueError(f"Unsupported norm_form {self.norm_form!r}.")
        if isinstance(self.val_ratio, bool) or not (0.0 < self.val_ratio < 0.5):
            raise ValueError(f"val_ratio must be in (0.0, 0.5), got {self.val_ratio!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {self.seed!r}.")


def canonical_doc_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized, lowercased, whitespace-collapsed text."""
    normalized = normalize_text(text)
    canonical = _WS_COLLAPSE_RE.sub(" ", normalized).lower()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _alpha_ratio(text: str) -> float:
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    alpha_count = sum(1 for ch in non_ws if ch.isalpha())
    return alpha_count / len(non_ws)


def clean_and_dedup_docs(
    texts: Iterable[str],
    cfg: CleanConfig,
    *,
    seen_hashes: set[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Normalize, length/quality filter, and exact-deduplicate documents deterministically."""
    seen = set(seen_hashes) if seen_hashes is not None else set()
    kept: list[str] = []
    stats = {
        "input_docs": 0,
        "kept_docs": 0,
        "dropped_short": 0,
        "dropped_long": 0,
        "dropped_low_alpha": 0,
        "dropped_dup": 0,
    }

    for raw in texts:
        stats["input_docs"] += 1
        doc = normalize_text(raw, form=cfg.norm_form)
        if len(doc) < cfg.min_chars:
            stats["dropped_short"] += 1
            continue
        if len(doc) > cfg.max_chars:
            stats["dropped_long"] += 1
            continue
        if _alpha_ratio(doc) < cfg.min_alpha_ratio:
            stats["dropped_low_alpha"] += 1
            continue
        doc_hash = canonical_doc_hash(doc)
        if doc_hash in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(doc_hash)
        kept.append(doc)
        stats["kept_docs"] += 1

    return kept, stats


def check_zero_overlap(train_docs: Sequence[str], val_docs: Sequence[str]) -> int:
    """Return count of exact canonical-hash overlaps between train and validation splits."""
    train_hashes = {canonical_doc_hash(d) for d in train_docs}
    val_hashes = {canonical_doc_hash(d) for d in val_docs}
    return len(train_hashes & val_hashes)


def split_train_val(
    docs: Sequence[str],
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Create a deterministic, disjoint train / validation split."""
    if isinstance(val_ratio, bool) or not (0.0 < val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0.0, 0.5), got {val_ratio!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}.")
    if len(docs) < 2:
        raise ValueError(f"Need at least 2 documents to split train/val, got {len(docs)}.")

    indices = list(range(len(docs)))
    random.Random(seed).shuffle(indices)

    n_val = max(1, min(len(docs) - 1, int(round(len(docs) * val_ratio))))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_docs = [docs[i] for i in train_idx]
    val_docs = [docs[i] for i in val_idx]

    overlap = check_zero_overlap(train_docs, val_docs)
    if overlap > 0:
        raise RuntimeError(
            f"Detected {overlap} overlapping duplicate document(s) across train/val splits. "
            "Run clean_and_dedup_docs() before splitting."
        )
    return train_docs, val_docs


def write_split_artifacts(
    train_docs: Sequence[str],
    val_docs: Sequence[str],
    output_dir: str | Path,
    *,
    clean_cfg: CleanConfig,
    clean_stats: Mapping[str, int] | None = None,
    source_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save ``train.jsonl``, ``val.jsonl``, and ``split_manifest.json``."""
    overlap = check_zero_overlap(train_docs, val_docs)
    if overlap > 0:
        raise RuntimeError(f"Refusing to write splits with {overlap} overlapping document(s).")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = write_corpus_jsonl(train_docs, out_dir / "train.jsonl")
    val_manifest = write_corpus_jsonl(val_docs, out_dir / "val.jsonl")

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "clean_config": asdict(clean_cfg),
        "clean_stats": dict(clean_stats) if clean_stats is not None else None,
        "source": dict(source_meta) if source_meta is not None else None,
        "splits": {
            "train": train_manifest,
            "val": val_manifest,
        },
        "zero_overlap_verified": True,
    }

    manifest_path = out_dir / "split_manifest.json"
    manifest_tmp = out_dir / "split_manifest.json.tmp"
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest_tmp.replace(manifest_path)
    return manifest
