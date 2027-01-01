"""Unit tests for packer.py, PackedTokenDataset, DataLoader, and prepare_pretrain_data.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prepare_pretrain_data  # noqa: E402
from pixir.tokenizer.corpus import write_corpus_jsonl  # noqa: E402
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer  # noqa: E402
from pixir.tokenizer.train_bpe import (  # noqa: E402
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)
from pixir.training.dataset import PackedTokenDataset, create_dataloader  # noqa: E402
from pixir.training.packer import compute_num_windows, encode_docs_to_bin  # noqa: E402


@pytest.fixture()
def mini_tokenizer(tmp_path: Path) -> tuple[PIXIRTokenizer, Path]:
    corpus = [
        "Gravity pulls objects toward one another across space and time.",
        "Clean documentation explains what changed, why, and how it works.",
        "Unit tests catch silent bugs before model training begins.",
        "Byte-level BPE preserves punctuation, casing, and UTF-8 emojis.",
    ] * 12
    cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok = train_bpe_from_iterator(corpus, cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(tok, cfg, tok_dir)
    return PIXIRTokenizer.load(tok_dir), tok_dir


@pytest.mark.parametrize(
    ("total_tokens", "seq_len", "stride", "expected"),
    [
        (0, 512, None, 0),
        (512, 512, None, 0),
        (513, 512, None, 1),
        (1024, 512, None, 1),
        (1025, 512, None, 2),
        (10, 4, 2, 3),  # windows start at 0, 2, 4 (read up to 5, 7, 9)
    ],
)
def test_compute_num_windows_boundaries(
    total_tokens: int,
    seq_len: int,
    stride: int | None,
    expected: int,
) -> None:
    assert compute_num_windows(total_tokens, seq_len, stride=stride) == expected


def test_encode_docs_to_bin_uint16_range_and_eos_separators(
    mini_tokenizer: tuple[PIXIRTokenizer, Path],
    tmp_path: Path,
) -> None:
    tok, _ = mini_tokenizer
    docs = ["First sentence here.", "Second sentence here."]
    bin_path = tmp_path / "packed.bin"
    stats = encode_docs_to_bin(docs, tok, bin_path, add_eos=True)

    assert stats["dtype"] == "uint16"
    assert stats["docs"] == 2
    assert stats["file_bytes"] == stats["tokens"] * 2
    assert stats["max_token_id"] < tok.vocab_size
    assert len(stats["sha256"]) == 64

    arr = np.fromfile(bin_path, dtype=np.uint16)
    assert arr.size == stats["tokens"]
    assert int(arr.min()) >= 0 and int(arr.max()) < tok.vocab_size
    # Exact 2 EOS separators (1 per document)
    assert int((arr == tok.eos_token_id).sum()) == 2
    assert int(arr[-1]) == tok.eos_token_id

    with pytest.raises(ValueError, match="No tokens produced"):
        encode_docs_to_bin(["", ""], tok, tmp_path / "empty.bin", add_eos=False)


def test_packed_dataset_512_shift_alignment_and_dataloader_reproducibility(
    tmp_path: Path,
) -> None:
    # Write deterministic monotonically increasing sequence of uint16 token IDs [0..1999]
    seq_len = 512
    tokens = np.arange(2000, dtype=np.uint16) % 8192
    bin_path = tmp_path / "train.bin"
    tokens.tofile(bin_path)

    ds = PackedTokenDataset(bin_path, seq_len=seq_len, vocab_size=8192)
    # (2000 - 1) // 512 == 3 exact windows
    assert len(ds) == 3

    for idx in range(len(ds)):
        x, y = ds[idx]
        assert x.shape == (512,) and y.shape == (512,)
        assert x.dtype == torch.long and y.dtype == torch.long
        assert x.is_contiguous() and y.is_contiguous()
        assert torch.equal(y[:-1], x[1:])
        assert int(x[0]) == idx * 512
        assert int(y[-1]) == idx * 512 + 512

    # Negative indexing & out-of-range error
    x_neg, _ = ds[-1]
    x_last, _ = ds[2]
    assert torch.equal(x_neg, x_last)
    with pytest.raises(IndexError):
        _ = ds[3]

    # DataLoader shapes and reproducible shuffle
    loader_a = create_dataloader(ds, batch_size=2, shuffle=True, seed=42, num_workers=0, pin_memory=False)
    loader_b = create_dataloader(ds, batch_size=2, shuffle=True, seed=42, num_workers=0, pin_memory=False)
    batches_a = list(loader_a)
    batches_b = list(loader_b)
    assert batches_a[0][0].shape == (2, 512)
    assert batches_a[0][1].shape == (2, 512)
    assert torch.equal(batches_a[0][0], batches_b[0][0])
    assert torch.equal(batches_a[0][1], batches_b[0][1])

    # Pickle safety for worker processes
    state = ds.__getstate__()
    assert state["_memmap"] is None


def test_packed_dataset_error_guards(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PackedTokenDataset(tmp_path / "missing.bin", seq_len=16)

    odd_file = tmp_path / "odd.bin"
    odd_file.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="multiple of 2"):
        PackedTokenDataset(odd_file, seq_len=1)

    short_file = tmp_path / "short.bin"
    np.arange(10, dtype=np.uint16).tofile(short_file)
    with pytest.raises(ValueError, match="need at least 17"):
        PackedTokenDataset(short_file, seq_len=16)


def test_prepare_pretrain_data_cli_offline_zero_bleed(
    mini_tokenizer: tuple[PIXIRTokenizer, Path],
    tmp_path: Path,
) -> None:
    tok, tok_dir = mini_tokenizer
    skip_doc = "Tokenizer document that must be skipped by skip-docs."
    excl_doc = "Excluded duplicate document matching tokenizer sample hash."
    raw_docs = [skip_doc, excl_doc] + [
        f"Unique educational paragraph number {i} explains a science topic clearly and accurately."
        for i in range(20)
    ] + [excl_doc]  # planted later duplicate!

    in_jsonl = tmp_path / "raw.jsonl"
    write_corpus_jsonl(raw_docs, in_jsonl)
    excl_jsonl = tmp_path / "excl.jsonl"
    write_corpus_jsonl([excl_doc], excl_jsonl)

    out_dir = tmp_path / "pretrain_out"
    rc = prepare_pretrain_data.main(
        [
            "--tokenizer-dir", str(tok_dir),
            "--output-dir", str(out_dir),
            "--source", "jsonl",
            "--input-path", str(in_jsonl),
            "--exclude-jsonl", str(excl_jsonl),
            "--skip-docs", "1",
            "--min-chars", "20",
            "--val-ratio", "0.2",
            "--seq-len", "16",
            "--seed", "42",
            "--save-splits",
        ]
    )
    assert rc == 0
    assert (out_dir / "train.bin").is_file()
    assert (out_dir / "val.bin").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "splits" / "split_manifest.json").is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["zero_overlap_verified"] is True
    assert manifest["clean_stats"]["kept_docs"] == 20
    assert manifest["clean_stats"]["dropped_dup"] == 2  # both copies of excl_doc!
    assert manifest["train"]["docs"] == 16
    assert manifest["val"]["docs"] == 4
    assert manifest["train"]["windows_at_seq_len"] > 0
    assert manifest["val"]["windows_at_seq_len"] > 0

    train_ds = PackedTokenDataset(out_dir / "train.bin", seq_len=16, vocab_size=tok.vocab_size)
    x, y = train_ds[0]
    assert x.shape == (16,) and torch.equal(y[:-1], x[1:])
