"""Train PIXIR's custom 8,192-vocab Byte-level BPE tokenizer from scratch."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tokenizers
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from pixir.tokenizer.corpus import (
    DEFAULT_HF_TOKENIZER_DATASET,
    DEFAULT_HF_TOKENIZER_SUBSET,
    DEFAULT_TOKENIZER_MAX_BYTES,
    iter_hf_streaming_texts,
    iter_jsonl_texts,
    iter_text_file,
    write_corpus_jsonl,
)
from pixir.tokenizer.normalize import DEFAULT_NORM_FORM, NormForm, iter_normalized_texts
from pixir.utils.config import load_config
from pixir.utils.logging import get_logger

BYTE_ALPHABET_SIZE = 256


@dataclass(frozen=True)
class BPETrainConfig:
    """Configuration for training PIXIR's Byte-level BPE tokenizer."""

    vocab_size: int = 8192
    min_frequency: int = 2
    pad_token: str = "<PAD>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"
    unk_token: str = "<UNK>"
    norm_form: NormForm = DEFAULT_NORM_FORM
    add_prefix_space: bool = False
    show_progress: bool = False

    def __post_init__(self) -> None:
        specials = self.special_tokens
        if any(not isinstance(tok, str) or not tok.strip() for tok in specials):
            raise ValueError("All special tokens must be non-empty strings.")
        if len(set(specials)) != len(specials):
            raise ValueError("All special tokens must be distinct.")
        min_vocab = len(specials) + BYTE_ALPHABET_SIZE
        if isinstance(self.vocab_size, bool) or self.vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be >= {min_vocab} ({len(specials)} specials + "
                f"{BYTE_ALPHABET_SIZE} UTF-8 bytes), got {self.vocab_size!r}."
            )
        if isinstance(self.min_frequency, bool) or self.min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {self.min_frequency!r}.")
        if self.norm_form not in {"NFC", "NFKC"}:
            raise ValueError(
                f"Unsupported norm_form {self.norm_form!r}; expected 'NFC' or 'NFKC'."
            )

    @property
    def special_tokens(self) -> tuple[str, str, str, str]:
        """Ordered special tokens locking IDs: PAD=0, BOS=1, EOS=2, UNK=3."""
        return (self.pad_token, self.bos_token, self.eos_token, self.unk_token)


def build_bpe_config_from_yaml(
    config_path: str | Path,
    *,
    min_frequency: int = 2,
    norm_form: NormForm = DEFAULT_NORM_FORM,
    add_prefix_space: bool = False,
    show_progress: bool = False,
) -> BPETrainConfig:
    """Create a ``BPETrainConfig`` synced with a project YAML config file."""
    cfg = load_config(config_path)
    return BPETrainConfig(
        vocab_size=cfg.tokenizer.vocab_size,
        min_frequency=min_frequency,
        pad_token=cfg.tokenizer.pad_token,
        bos_token=cfg.tokenizer.bos_token,
        eos_token=cfg.tokenizer.eos_token,
        unk_token=cfg.tokenizer.unk_token,
        norm_form=norm_form,
        add_prefix_space=add_prefix_space,
        show_progress=show_progress,
    )


def build_empty_byte_level_bpe(cfg: BPETrainConfig) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Construct an untrained Byte-level BPE tokenizer and matching trainer."""
    tokenizer = Tokenizer(models.BPE(unk_token=cfg.unk_token))
    tokenizer.normalizer = (
        normalizers.NFC() if cfg.norm_form == "NFC" else normalizers.NFKC()
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=cfg.add_prefix_space
    )
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=list(cfg.special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=cfg.show_progress,
    )
    return tokenizer, trainer


def _verify_special_ids(tokenizer: Tokenizer, cfg: BPETrainConfig) -> dict[str, int]:
    expected = {tok: idx for idx, tok in enumerate(cfg.special_tokens)}
    actual: dict[str, int] = {}
    for tok, expected_id in expected.items():
        tok_id = tokenizer.token_to_id(tok)
        if tok_id != expected_id:
            raise RuntimeError(
                f"Special token {tok!r} got ID {tok_id}, expected {expected_id}."
            )
        actual[tok] = tok_id
    return actual


def train_bpe_from_iterator(
    texts: Iterable[str],
    cfg: BPETrainConfig,
    *,
    normalize: bool = True,
    min_chars: int = 1,
) -> Tokenizer:
    """Train a Byte-level BPE tokenizer from an iterable of text documents."""
    source_iter = (
        iter_normalized_texts(texts, form=cfg.norm_form, min_chars=min_chars)
        if normalize
        else (doc for doc in texts if len(doc) >= min_chars)
    )

    doc_count = 0

    def _counting_iter() -> Iterable[str]:
        nonlocal doc_count
        for doc in source_iter:
            doc_count += 1
            yield doc

    tokenizer, trainer = build_empty_byte_level_bpe(cfg)
    tokenizer.train_from_iterator(_counting_iter(), trainer=trainer)
    if doc_count == 0:
        raise ValueError("Cannot train tokenizer on an empty corpus (0 usable documents).")

    _verify_special_ids(tokenizer, cfg)
    return tokenizer


def save_tokenizer_artifacts(
    tokenizer: Tokenizer,
    cfg: BPETrainConfig,
    output_dir: str | Path,
    *,
    corpus_metadata: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Atomically write ``tokenizer.json`` and ``tokenizer_config.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    special_ids = _verify_special_ids(tokenizer, cfg)
    tok_json_path = out_dir / "tokenizer.json"
    tok_json_tmp = out_dir / "tokenizer.json.tmp"
    tokenizer.save(str(tok_json_tmp))
    tok_json_tmp.replace(tok_json_path)

    meta: dict[str, Any] = {
        "name": "pixir-bpe",
        "type": "byte_level_bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "target_vocab_size": cfg.vocab_size,
        "min_frequency": cfg.min_frequency,
        "norm_form": cfg.norm_form,
        "preserve_case": True,
        "add_prefix_space": cfg.add_prefix_space,
        "pad_token": cfg.pad_token,
        "bos_token": cfg.bos_token,
        "eos_token": cfg.eos_token,
        "unk_token": cfg.unk_token,
        "special_token_ids": special_ids,
        "tokenizers_version": tokenizers.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if corpus_metadata is not None:
        meta["corpus"] = dict(corpus_metadata)

    cfg_json_path = out_dir / "tokenizer_config.json"
    cfg_json_tmp = out_dir / "tokenizer_config.json.tmp"
    cfg_json_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg_json_tmp.replace(cfg_json_path)

    return {
        "tokenizer_json": str(tok_json_path),
        "tokenizer_config_json": str(cfg_json_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train PIXIR's custom Byte-level BPE tokenizer."
    )
    parser.add_argument("--config", default="configs/model_4180k.yaml", help="YAML config path.")
    parser.add_argument("--source", choices=("hf", "jsonl", "text"), default="hf")
    parser.add_argument("--dataset", default=DEFAULT_HF_TOKENIZER_DATASET)
    parser.add_argument("--subset", default=DEFAULT_HF_TOKENIZER_SUBSET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--input-path", default=None, help="Local JSONL or text file path.")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_TOKENIZER_MAX_BYTES)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--corpus-out",
        default=None,
        help="Optional JSONL path to cache the exact streamed corpus + SHA-256.",
    )
    parser.add_argument("--output-dir", default="artifacts/tokenizer")
    parser.add_argument("--show-progress", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training and exporting PIXIR tokenizer artifacts."""
    args = _build_arg_parser().parse_args(argv)
    logger = get_logger("pixir.tokenizer.train")

    cfg = build_bpe_config_from_yaml(
        args.config,
        min_frequency=args.min_frequency,
        show_progress=args.show_progress,
    )

    if args.source == "hf":
        raw_stream = iter_hf_streaming_texts(
            dataset_name=args.dataset,
            subset=args.subset,
            split=args.split,
            text_key=args.text_key,
            max_bytes=args.max_bytes,
            min_chars=args.min_chars,
            normalize=True,
            norm_form=cfg.norm_form,
        )
        corpus_meta: dict[str, Any] = {
            "source": "hf",
            "dataset": args.dataset,
            "subset": args.subset,
            "split": args.split,
            "license": "ODC-By v1.0" if args.dataset == DEFAULT_HF_TOKENIZER_DATASET else "verify_policy",
            "max_bytes": args.max_bytes,
        }
    elif args.source == "jsonl":
        if not args.input_path:
            raise ValueError("--input-path is required when --source jsonl.")
        raw_stream = iter_jsonl_texts(
            args.input_path,
            text_key=args.text_key,
            normalize=True,
            norm_form=cfg.norm_form,
            min_chars=args.min_chars,
            max_bytes=args.max_bytes,
        )
        corpus_meta = {"source": "jsonl", "input_path": str(args.input_path), "max_bytes": args.max_bytes}
    else:
        if not args.input_path:
            raise ValueError("--input-path is required when --source text.")
        raw_stream = iter_text_file(
            args.input_path,
            normalize=True,
            norm_form=cfg.norm_form,
            min_chars=args.min_chars,
            max_bytes=args.max_bytes,
        )
        corpus_meta = {"source": "text", "input_path": str(args.input_path), "max_bytes": args.max_bytes}

    if args.corpus_out:
        logger.info("Caching normalized corpus sample to %s (max_bytes=%d)", args.corpus_out, args.max_bytes)
        manifest = write_corpus_jsonl(raw_stream, args.corpus_out, max_bytes=args.max_bytes)
        corpus_meta.update(manifest)
        logger.info(
            "Cached %d docs (%d text bytes, sha256=%s)",
            manifest["docs"],
            manifest["text_bytes"],
            manifest["sha256"][:16],
        )
        train_stream = iter_jsonl_texts(args.corpus_out, normalize=False, min_chars=1)
        normalize_during_train = False
    else:
        train_stream = raw_stream
        normalize_during_train = False

    logger.info(
        "Training Byte-level BPE tokenizer (target vocab_size=%d, min_frequency=%d, norm=%s)",
        cfg.vocab_size,
        cfg.min_frequency,
        cfg.norm_form,
    )
    tokenizer = train_bpe_from_iterator(
        train_stream,
        cfg,
        normalize=normalize_during_train,
        min_chars=1,
    )
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != cfg.vocab_size:
        logger.warning(
            "Trained vocab_size=%d differs from target=%d (corpus may be too small or min_frequency too high).",
            actual_vocab,
            cfg.vocab_size,
        )

    saved = save_tokenizer_artifacts(
        tokenizer,
        cfg,
        args.output_dir,
        corpus_metadata=corpus_meta,
    )
    summary = {"vocab_size": actual_vocab, **saved, "corpus": corpus_meta}
    logger.info("Saved tokenizer artifacts: %s", json.dumps(saved))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
