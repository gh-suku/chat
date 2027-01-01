"""Unit tests for Stage 1 cleaning, deduplication, and train/val splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pixir.training.data_clean import (
    CleanConfig,
    canonical_doc_hash,
    check_zero_overlap,
    clean_and_dedup_docs,
    split_train_val,
    write_split_artifacts,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_chars": 0},
        {"min_chars": True},
        {"min_chars": 50, "max_chars": 20},
        {"min_alpha_ratio": -0.1},
        {"min_alpha_ratio": 1.1},
        {"norm_form": "NFD"},
        {"val_ratio": 0.0},
        {"val_ratio": 0.5},
        {"seed": -1},
    ],
)
def test_clean_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        CleanConfig(**kwargs)


def test_clean_and_dedup_filters_short_long_garbage_and_duplicates() -> None:
    cfg = CleanConfig(min_chars=25, max_chars=200, min_alpha_ratio=0.6)
    raw = [
        "too short",
        "1234567890 !!! ### $$$ 999999 000000 111111",
        "A" * 250,
        "\ufeff  This is a clean educational sentence about gravity.  ",
        "this is a clean educational   sentence about gravity.",  # canonical dup!
        "Another distinct document explaining how light scatters in the sky.",
    ]

    docs_a, stats_a = clean_and_dedup_docs(raw, cfg)
    docs_b, stats_b = clean_and_dedup_docs(raw, cfg)
    assert docs_a == docs_b
    assert stats_a == stats_b
    assert stats_a == {
        "input_docs": 6,
        "kept_docs": 2,
        "dropped_short": 1,
        "dropped_long": 1,
        "dropped_low_alpha": 1,
        "dropped_dup": 1,
    }
    assert len(docs_a) == 2
    assert "\ufeff" not in docs_a[0]
    assert canonical_doc_hash(raw[3]) == canonical_doc_hash(raw[4])


def test_clean_and_dedup_honors_preseeded_exclusion_hashes() -> None:
    cfg = CleanConfig(min_chars=20, max_chars=200, min_alpha_ratio=0.5)
    excluded = "Reserved tokenizer or eval sentence that must be excluded."
    keep = "Fresh training document that should pass cleaning cleanly."
    docs, stats = clean_and_dedup_docs(
        [excluded, keep],
        cfg,
        seen_hashes={canonical_doc_hash(excluded)},
    )
    assert docs == [keep]
    assert stats["dropped_dup"] == 1


def test_split_train_val_deterministic_disjoint_and_guards() -> None:
    docs = [f"Educational paragraph number {i} explains a clear concept." for i in range(40)]
    t1, v1 = split_train_val(docs, val_ratio=0.1, seed=42)
    t2, v2 = split_train_val(docs, val_ratio=0.1, seed=42)
    assert t1 == t2 and v1 == v2
    assert len(v1) == 4 and len(t1) == 36
    assert check_zero_overlap(t1, v1) == 0

    # Different seed changes assignment
    t3, v3 = split_train_val(docs, val_ratio=0.1, seed=99)
    assert v3 != v1

    # Raw duplicates must raise RuntimeError instead of leaking across splits
    with pytest.raises(RuntimeError, match="overlapping duplicate"):
        split_train_val(["Same doc text here.", "same   doc text here."], val_ratio=0.4, seed=1)

    with pytest.raises(ValueError, match="at least 2"):
        split_train_val(["only one"], val_ratio=0.1, seed=42)


def test_write_split_artifacts_manifest_and_sha256(tmp_path: Path) -> None:
    cfg = CleanConfig(min_chars=10, max_chars=200, val_ratio=0.25, seed=42)
    raw = [f"Clean sample document number {i} with enough letters." for i in range(8)]
    cleaned, stats = clean_and_dedup_docs(raw, cfg)
    train_docs, val_docs = split_train_val(cleaned, val_ratio=cfg.val_ratio, seed=cfg.seed)

    out_dir = tmp_path / "splits"
    manifest = write_split_artifacts(
        train_docs,
        val_docs,
        out_dir,
        clean_cfg=cfg,
        clean_stats=stats,
        source_meta={"dataset": "HuggingFaceFW/fineweb-edu", "license": "ODC-By v1.0"},
    )
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "val.jsonl").is_file()
    assert (out_dir / "split_manifest.json").is_file()
    assert manifest["zero_overlap_verified"] is True
    assert manifest["splits"]["train"]["docs"] == 6
    assert manifest["splits"]["val"]["docs"] == 2

    disk_manifest = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["splits"]["train"]["sha256"] == manifest["splits"]["train"]["sha256"]
    assert disk_manifest["splits"]["val"]["sha256"] == manifest["splits"]["val"]["sha256"]

    with pytest.raises(RuntimeError, match="overlapping"):
        write_split_artifacts(["dup doc"], ["dup doc"], tmp_path / "bad", clean_cfg=cfg)
