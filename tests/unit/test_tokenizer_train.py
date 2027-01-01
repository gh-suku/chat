"""Unit tests for text normalization, corpus loaders, and Byte-level BPE training."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer, pre_tokenizers, trainers

from pixir.tokenizer.corpus import (
    iter_hf_streaming_texts,
    iter_jsonl_texts,
    iter_text_file,
    write_corpus_jsonl,
)
from pixir.tokenizer.normalize import iter_normalized_texts, normalize_text
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    build_bpe_config_from_yaml,
    main as train_bpe_main,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_CONFIG = REPO_ROOT / "configs" / "model_4180k.yaml"


def _synthetic_english_corpus(num_docs: int = 400) -> list[str]:
    """Build a deterministic rich fixture corpus that hits 8,192 BPE vocab quickly."""
    rng = random.Random(42)
    prefixes = [
        "alpha", "beta", "gamma", "delta", "solar", "lunar", "micro", "macro",
        "hyper", "cyber", "proto", "inter", "trans", "under", "super", "multi",
        "clean", "smart", "quick", "bright", "clear", "plain", "fresh", "solid",
    ]
    roots = [
        "model", "token", "layer", "block", "graph", "query", "index", "cache",
        "stack", "frame", "story", "guide", "notes", "table", "chart", "logic",
        "voice", "reply", "draft", "check", "score", "train", "build", "parse",
        "merge", "split", "clean", "fetch", "write", "speak", "learn", "think",
    ]
    suffixes = [
        "ing", "ed", "er", "ers", "ion", "ity", "ment", "ness", "able", "wise",
        "ify", "ize", "al", "ic", "ly", "s", "01", "02", "2027", "!", "?", ".",
    ]
    # Generate enough distinct combinations so BPE easily fills 8,192 merges.
    words = [f"{p}{r}{s}" for p in prefixes for r in roots for s in suffixes]
    rng.shuffle(words)
    docs: list[str] = [
        "Hello world! Fix the grammar: i has a apple.\n\nCan you rewrite this clearly? 👩‍💻",
        "Café résumé naïve — UTF-8 accents, punctuation, and smart “quotes” stay intact.",
    ]
    chunk_size = 50
    for start in range(0, min(len(words), num_docs * chunk_size), chunk_size):
        chunk = words[start : start + chunk_size]
        docs.append(" ".join(chunk) + ".")
    return docs


# --- Regression test for Entry #0015 (tokenizers<1.0.0 pin) ---


def test_tokenizers_training_api_available() -> None:
    assert hasattr(trainers, "BpeTrainer")
    assert hasattr(pre_tokenizers, "ByteLevel")


# --- normalize.py ---


@pytest.mark.parametrize(
    "sample",
    [
        "",
        "Hello World!",
        "\ufeff  Hello\u00a0\u00a0World!\r\n\r\n\r\n\x00I\thas  e\u0301  👩\u200d💻  ",
        "Line 1\rLine 2\u200b\u200c\u2060\n\n\n\nLine 3",
        "Keep Case & Punctuation: Yes, No? (2 + 2 = 4)!",
    ],
)
def test_normalize_text_is_idempotent(sample: str) -> None:
    once = normalize_text(sample)
    twice = normalize_text(once)
    assert once == twice


def test_normalize_text_preserves_case_accents_and_zwj_emoji() -> None:
    raw = "\ufeff  Hello\u00a0World!\r\n\r\n\r\n\x00e\u0301 👩\u200d💻  "
    cleaned = normalize_text(raw)
    assert cleaned == "Hello World!\n\né 👩\u200d💻"
    assert "\ufeff" not in cleaned
    assert "\x00" not in cleaned


def test_normalize_text_nfc_vs_nfkc() -> None:
    assert normalize_text("x²", form="NFC") == "x²"
    assert normalize_text("x²", form="NFKC") == "x2"


def test_normalize_text_newline_cap_and_validation() -> None:
    assert normalize_text("a\n\n\nb", max_consecutive_newlines=1) == "a\nb"
    assert normalize_text("a\n\n\nb", max_consecutive_newlines=2) == "a\n\nb"
    with pytest.raises(TypeError):
        normalize_text(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported normalization form"):
        normalize_text("hi", form="NFD")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_consecutive_newlines"):
        normalize_text("hi", max_consecutive_newlines=0)


def test_iter_normalized_texts_filters_short_docs() -> None:
    out = list(iter_normalized_texts(["  ", "hi", "  hello world  "], min_chars=5))
    assert out == ["hello world"]


# --- corpus.py ---


def test_iter_text_file_normalizes_and_caps_bytes(tmp_path: Path) -> None:
    fp = tmp_path / "sample.txt"
    fp.write_text("  first line  \n\nx\nsecond line\nthird line\n", encoding="utf-8")
    docs = list(iter_text_file(fp, min_chars=3, max_bytes=20))
    assert docs == ["first line"]
    all_docs = list(iter_text_file(fp, min_chars=3))
    assert all_docs == ["first line", "second line", "third line"]
    with pytest.raises(FileNotFoundError):
        list(iter_text_file(tmp_path / "missing.txt"))


def test_iter_jsonl_texts_and_validation(tmp_path: Path) -> None:
    jp = tmp_path / "docs.jsonl"
    jp.write_text(
        '\n{"text": "  Alpha doc  "}\n\n{"text": "Beta doc"}\n',
        encoding="utf-8",
    )
    assert list(iter_jsonl_texts(jp)) == ["Alpha doc", "Beta doc"]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"other": 123}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="string field 'text'"):
        list(iter_jsonl_texts(bad))


def test_iter_hf_streaming_texts_offline_and_byte_cap() -> None:
    rows = [
        {"text": None},
        {"text": "tiny"},
        {"text": "A" * 30},
        {"text": "B" * 30},
        {"text": "C" * 30},
    ]
    calls: list[dict[str, Any]] = []

    def fake_loader(path: str, *, name: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"dataset": path, "subset": name, **kwargs})
        return rows

    got = list(
        iter_hf_streaming_texts(
            "HuggingFaceFW/fineweb-edu",
            subset="sample-10BT",
            max_bytes=60,
            min_chars=10,
            dataset_loader=fake_loader,
        )
    )
    assert got == ["A" * 30, "B" * 30]
    assert calls[0]["streaming"] is True


def test_write_corpus_jsonl_atomic_manifest_sha256(tmp_path: Path) -> None:
    out_path = tmp_path / "raw" / "sample.jsonl"
    manifest = write_corpus_jsonl(["Hello", "World", "Ignored"], out_path, max_bytes=10)
    assert out_path.is_file()
    assert not out_path.with_suffix(".jsonl.tmp").exists()
    raw_bytes = out_path.read_bytes()
    assert manifest["docs"] == 2
    assert manifest["text_bytes"] == 10
    assert manifest["sha256"] == hashlib.sha256(raw_bytes).hexdigest()


# --- train_bpe.py ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 259},
        {"vocab_size": True},
        {"min_frequency": 0},
        {"pad_token": ""},
        {"bos_token": "<PAD>"},
        {"norm_form": "NFD"},
    ],
)
def test_bpe_train_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BPETrainConfig(**kwargs)


def test_build_bpe_config_from_yaml_matches_project_config() -> None:
    cfg = build_bpe_config_from_yaml(BASELINE_CONFIG)
    assert cfg.vocab_size == 8192
    assert cfg.special_tokens == ("<PAD>", "<BOS>", "<EOS>", "<UNK>")


def test_train_bpe_exact_vocab_8192_specials_and_roundtrip() -> None:
    corpus = _synthetic_english_corpus(num_docs=400)
    cfg = BPETrainConfig(vocab_size=8192, min_frequency=1, show_progress=False)
    tok = train_bpe_from_iterator(corpus, cfg)

    assert tok.get_vocab_size() == 8192
    assert tok.token_to_id("<PAD>") == 0
    assert tok.token_to_id("<BOS>") == 1
    assert tok.token_to_id("<EOS>") == 2
    assert tok.token_to_id("<UNK>") == 3
    assert len({tok.token_to_id(s) for s in cfg.special_tokens}) == 4

    for probe in (
        "Hello world! Fix the grammar: i has a apple.",
        "Café résumé naïve 👩‍💻\n\nSecond paragraph!",
        "Unseen symbols: § ¶ € £ ™ ¿ ¡",
    ):
        enc = tok.encode(probe)
        assert tok.token_to_id("<UNK>") not in enc.ids
        assert tok.decode(enc.ids) == probe


def test_train_bpe_is_deterministic_on_fixture_corpus() -> None:
    corpus = [
        "PIXIR builds a small language model from scratch.",
        "Byte-level BPE keeps UTF-8 text and emojis intact.",
        "Grammar correction preserves casing and punctuation!",
    ] * 10
    cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok_a = train_bpe_from_iterator(corpus, cfg)
    tok_b = train_bpe_from_iterator(corpus, cfg)
    assert tok_a.to_str() == tok_b.to_str()


def test_train_bpe_rejects_empty_corpus() -> None:
    cfg = BPETrainConfig(vocab_size=300, min_frequency=1)
    with pytest.raises(ValueError, match="empty corpus"):
        train_bpe_from_iterator(["   ", "\n\n"], cfg)


def test_save_artifacts_and_cli_roundtrip(tmp_path: Path) -> None:
    corpus = _synthetic_english_corpus(num_docs=20)
    corpus_file = tmp_path / "input.jsonl"
    write_corpus_jsonl(corpus, corpus_file)

    out_dir = tmp_path / "tok_out"
    cached_corpus = tmp_path / "cached.jsonl"
    exit_code = train_bpe_main(
        [
            "--config", str(BASELINE_CONFIG),
            "--source", "jsonl",
            "--input-path", str(corpus_file),
            "--min-chars", "1",
            "--min-frequency", "1",
            "--corpus-out", str(cached_corpus),
            "--output-dir", str(out_dir),
        ]
    )
    assert exit_code == 0
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert cached_corpus.is_file()

    reloaded = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    cfg_meta = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg_meta["type"] == "byte_level_bpe"
    assert cfg_meta["vocab_size"] == reloaded.get_vocab_size()
    assert cfg_meta["special_token_ids"] == {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3}
    assert len(cfg_meta["corpus"]["sha256"]) == 64

    # Also verify save_tokenizer_artifacts standalone helper preserves IDs identically.
    small_cfg = BPETrainConfig(vocab_size=300, min_frequency=1)
    small_tok = train_bpe_from_iterator(corpus[:5], small_cfg)
    small_dir = tmp_path / "small"
    save_tokenizer_artifacts(small_tok, small_cfg, small_dir)
    small_reloaded = Tokenizer.from_file(str(small_dir / "tokenizer.json"))
    sample = "Hello world! 👩‍💻"
    assert small_reloaded.encode(sample).ids == small_tok.encode(sample).ids
