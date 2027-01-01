"""Unit tests for the PIXIRTokenizer wrapper class."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer

from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


@pytest.fixture()
def sample_tokenizer(tmp_path: Path) -> PIXIRTokenizer:
    corpus = [
        "Hello world! Fix the grammar: i has a apple.",
        "Explain gravity simply in two sentences.\n\nKeep it clear!",
        "Café résumé naïve — smart quotes “ok” and emojis 👩‍💻 🚀.",
        "The quick brown fox jumps over the lazy dog 1234567890.",
    ] * 12
    cfg = BPETrainConfig(vocab_size=384, min_frequency=2, show_progress=False)
    backend = train_bpe_from_iterator(corpus, cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(
        backend,
        cfg,
        tok_dir,
        corpus_metadata={"dataset": "fixture", "sha256": "abc123"},
    )
    return PIXIRTokenizer.load(tok_dir)


def test_properties_and_special_token_ids(sample_tokenizer: PIXIRTokenizer) -> None:
    assert sample_tokenizer.vocab_size == sample_tokenizer.backend.get_vocab_size()
    assert sample_tokenizer.pad_token == "<PAD>"
    assert sample_tokenizer.bos_token == "<BOS>"
    assert sample_tokenizer.eos_token == "<EOS>"
    assert sample_tokenizer.unk_token == "<UNK>"
    assert sample_tokenizer.pad_token_id == 0
    assert sample_tokenizer.bos_token_id == 1
    assert sample_tokenizer.eos_token_id == 2
    assert sample_tokenizer.unk_token_id == 3
    assert sample_tokenizer.norm_form == "NFC"
    assert sample_tokenizer.metadata["corpus"]["dataset"] == "fixture"
    # Mutating returned copies does not affect internal state.
    ids_copy = sample_tokenizer.special_token_ids
    ids_copy["<PAD>"] = 99
    assert sample_tokenizer.pad_token_id == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello world!",
        "  leading and   multiple   spaces  ",
        "Line 1\n\nLine 2\tindented",
        "Café résumé naïve — ¿Cómo estás?",
        "Emojis: 😀 🔥 👩\u200d💻 🇮🇳",
        "Rare symbols: § ¶ € £ ™ ≈ ≠ ∑ √",
    ],
)
def test_encode_decode_roundtrip_ascii_utf8_emojis(
    sample_tokenizer: PIXIRTokenizer,
    text: str,
) -> None:
    ids = sample_tokenizer.encode(text)
    assert sample_tokenizer.unk_token_id not in ids
    assert sample_tokenizer.decode(ids) == text


def test_encode_empty_string_and_specials(sample_tokenizer: PIXIRTokenizer) -> None:
    assert sample_tokenizer.encode("") == []
    assert sample_tokenizer.encode("", add_bos=True) == [sample_tokenizer.bos_token_id]
    assert sample_tokenizer.encode("", add_eos=True) == [sample_tokenizer.eos_token_id]
    assert sample_tokenizer.encode("", add_bos=True, add_eos=True) == [
        sample_tokenizer.bos_token_id,
        sample_tokenizer.eos_token_id,
    ]


def test_encode_normalize_flag(sample_tokenizer: PIXIRTokenizer) -> None:
    raw = "  Hello\u00a0\u00a0World!\r\n\r\n\r\nNext  "
    assert sample_tokenizer.decode(sample_tokenizer.encode(raw, normalize=True)) == (
        "Hello World!\n\nNext"
    )


def test_encode_truncation_preserves_bos_and_eos(sample_tokenizer: PIXIRTokenizer) -> None:
    long_text = "word " * 100
    ids = sample_tokenizer.encode(long_text, add_bos=True, add_eos=True, max_length=12)
    assert len(ids) == 12
    assert ids[0] == sample_tokenizer.bos_token_id
    assert ids[-1] == sample_tokenizer.eos_token_id

    with pytest.raises(ValueError, match="truncate=False"):
        sample_tokenizer.encode(long_text, add_bos=True, add_eos=True, max_length=12, truncate=False)

    with pytest.raises(ValueError, match="too small"):
        sample_tokenizer.encode("hi", add_bos=True, add_eos=True, max_length=1)

    with pytest.raises(ValueError, match="positive int"):
        sample_tokenizer.encode("hi", max_length=0)


def test_decode_skip_special_tokens_and_partial_utf8_safe(
    sample_tokenizer: PIXIRTokenizer,
) -> None:
    ids = sample_tokenizer.encode("Hello!", add_bos=True, add_eos=True)
    padded = [*ids, sample_tokenizer.pad_token_id, sample_tokenizer.pad_token_id]
    assert sample_tokenizer.decode(padded, skip_special_tokens=True) == "Hello!"
    kept = sample_tokenizer.decode(padded, skip_special_tokens=False)
    assert "<BOS>" in kept and "<EOS>" in kept and "<PAD>" in kept

    assert sample_tokenizer.decode([]) == ""

    # Single byte from a multi-byte emoji should decode safely without raising UnicodeDecodeError.
    emoji_ids = sample_tokenizer.encode("👩‍💻")
    assert isinstance(sample_tokenizer.decode(emoji_ids[:1]), str)

    with pytest.raises(ValueError, match="out of valid range"):
        sample_tokenizer.decode([sample_tokenizer.vocab_size])
    with pytest.raises(ValueError, match="out of valid range"):
        sample_tokenizer.decode([-1])
    with pytest.raises(ValueError, match="Token ID must be an int"):
        sample_tokenizer.decode([True])  # type: ignore[list-item]


def test_encode_batch_right_padding_and_attention_mask(
    sample_tokenizer: PIXIRTokenizer,
) -> None:
    assert sample_tokenizer.encode_batch([]) == {"input_ids": [], "attention_mask": []}

    batch = sample_tokenizer.encode_batch(
        ["Hi", "A much longer sentence here!"],
        add_bos=True,
        add_eos=True,
    )
    ids = batch["input_ids"]
    mask = batch["attention_mask"]
    assert len(ids) == 2 and len(mask) == 2
    assert len(ids[0]) == len(ids[1]) == len(mask[0]) == len(mask[1])

    short_len = sum(mask[0])
    assert short_len < len(ids[0])
    assert all(m == 1 for m in mask[0][:short_len])
    assert all(m == 0 for m in mask[0][short_len:])
    assert all(t == sample_tokenizer.pad_token_id for t in ids[0][short_len:])
    assert ids[0][0] == sample_tokenizer.bos_token_id
    assert ids[0][short_len - 1] == sample_tokenizer.eos_token_id

    # Explicit pad_to_max_length
    fixed = sample_tokenizer.encode_batch(
        ["Hi", ""],
        max_length=16,
        pad_to_max_length=True,
    )
    assert all(len(row) == 16 for row in fixed["input_ids"])
    assert sum(fixed["attention_mask"][1]) == 0

    # Unpadded batch preserves distinct lengths
    unpadded = sample_tokenizer.encode_batch(["Hi", "A longer sentence!"], pad=False)
    assert len(unpadded["input_ids"][0]) < len(unpadded["input_ids"][1])
    assert all(all(m == 1 for m in row) for row in unpadded["attention_mask"])

    with pytest.raises(TypeError):
        sample_tokenizer.encode_batch("single string")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires max_length"):
        sample_tokenizer.encode_batch(["hi"], pad_to_max_length=True)
    with pytest.raises(ValueError, match="requires pad=True"):
        sample_tokenizer.encode_batch(["hi"], pad=False, max_length=8, pad_to_max_length=True)


def test_save_and_load_identity_and_validation(
    sample_tokenizer: PIXIRTokenizer,
    tmp_path: Path,
) -> None:
    save_dir = tmp_path / "resaved"
    paths = sample_tokenizer.save(save_dir)
    assert Path(paths["tokenizer_json"]).is_file()
    assert Path(paths["tokenizer_config_json"]).is_file()

    reloaded = PIXIRTokenizer.load(save_dir)
    assert reloaded.vocab_size == sample_tokenizer.vocab_size
    assert reloaded.special_token_ids == sample_tokenizer.special_token_ids
    assert reloaded.metadata["corpus"]["sha256"] == "abc123"

    for probe in ("Hello world! 👩‍💻", "Fix the grammar: i has a apple.\n\nPlease."):
        assert reloaded.encode(probe, add_bos=True, add_eos=True) == sample_tokenizer.encode(
            probe, add_bos=True, add_eos=True
        )
        assert reloaded.decode(reloaded.encode(probe)) == probe

    # Missing file errors
    with pytest.raises(FileNotFoundError):
        PIXIRTokenizer.load(tmp_path / "missing")

    # Vocab size mismatch detected
    bad_dir = tmp_path / "bad_vocab"
    sample_tokenizer.save(bad_dir)
    cfg_path = bad_dir / "tokenizer_config.json"
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta["vocab_size"] = 9999
    cfg_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Vocab size mismatch"):
        PIXIRTokenizer.load(bad_dir)

    # Special token ID mismatch detected
    bad_special_dir = tmp_path / "bad_special"
    sample_tokenizer.save(bad_special_dir)
    cfg_path = bad_special_dir / "tokenizer_config.json"
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta["special_token_ids"]["<BOS>"] = 42
    cfg_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Special token ID mismatch"):
        PIXIRTokenizer.load(bad_special_dir)

    # Missing special token in backend rejected
    with pytest.raises(ValueError, match="missing from tokenizer vocabulary"):
        PIXIRTokenizer(sample_tokenizer.backend, bos_token="<NO_SUCH_TOK>")
    with pytest.raises(TypeError):
        PIXIRTokenizer("not a tokenizer")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distinct"):
        PIXIRTokenizer(sample_tokenizer.backend, bos_token="<PAD>")
    assert isinstance(Tokenizer.from_file(paths["tokenizer_json"]), Tokenizer)
