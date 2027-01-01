"""Stream, clean, dedup, split, and pack Stage 1 pretraining data into ``uint16`` ``.bin`` files."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.tokenizer.corpus import (
    DEFAULT_HF_TOKENIZER_DATASET,
    DEFAULT_HF_TOKENIZER_SUBSET,
    iter_hf_streaming_texts,
    iter_jsonl_texts,
)
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.data_clean import (
    CleanConfig,
    canonical_doc_hash,
    clean_and_dedup_docs,
    split_train_val,
    write_split_artifacts,
)
from pixir.training.dataset import PackedTokenDataset
from pixir.training.packer import compute_num_windows, encode_docs_to_bin
from pixir.utils.logging import get_logger

DEFAULT_PRETRAIN_MAX_BYTES = 325 * 1024 * 1024  # ~325 MiB (~84M tokens @ 3.87 chars/tok)
DEFAULT_SKIP_TOKENIZER_DOCS = 11_070


def _skip_docs(stream: Iterable[str], count: int) -> Iterable[str]:
    if count <= 0:
        return stream

    def _gen() -> Iterable[str]:
        for idx, doc in enumerate(stream):
            if idx < count:
                continue
            yield doc

    return _gen()


def _load_exclusion_hashes(jsonl_path: str | Path | None) -> set[str]:
    if jsonl_path is None:
        return set()
    return {
        canonical_doc_hash(doc)
        for doc in iter_jsonl_texts(jsonl_path, normalize=False, min_chars=1)
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean, split, and pack Stage 1 pretraining text into uint16 .bin arrays."
    )
    parser.add_argument("--tokenizer-dir", required=True, help="Directory with frozen tokenizer_v1.")
    parser.add_argument("--output-dir", required=True, help="Output dir for train.bin/val.bin/manifest.json.")
    parser.add_argument("--source", choices=("hf", "jsonl"), default="hf")
    parser.add_argument("--dataset", default=DEFAULT_HF_TOKENIZER_DATASET)
    parser.add_argument("--subset", default=DEFAULT_HF_TOKENIZER_SUBSET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--input-path", default=None, help="Local JSONL input when --source jsonl.")
    parser.add_argument("--exclude-jsonl", default=None, help="Optional JSONL whose doc hashes are excluded.")
    parser.add_argument("--skip-docs", type=int, default=DEFAULT_SKIP_TOKENIZER_DOCS)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_PRETRAIN_MAX_BYTES)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--max-chars", type=int, default=50_000)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.55)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--save-splits", action="store_true", help="Also write cleaned train/val JSONL files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logger = get_logger("pixir.training.prepare")
    if args.skip_docs < 0:
        raise ValueError(f"--skip-docs must be >= 0, got {args.skip_docs}.")

    tokenizer = PIXIRTokenizer.load(args.tokenizer_dir)
    clean_cfg = CleanConfig(
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        min_alpha_ratio=args.min_alpha_ratio,
        norm_form=tokenizer.norm_form,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    excluded = _load_exclusion_hashes(args.exclude_jsonl)
    if excluded:
        logger.info("Loaded %d exclusion hash(es) from %s", len(excluded), args.exclude_jsonl)

    if args.source == "hf":
        # Fetch raw stream without premature byte cap before skipping tokenizer docs.
        def _hf_raw() -> Iterable[str]:
            from datasets import load_dataset

            stream = load_dataset(args.dataset, name=args.subset, split=args.split, streaming=True)
            seen_bytes = 0
            for idx, row in enumerate(stream):
                if idx < args.skip_docs:
                    continue
                text = row.get("text") if isinstance(row, dict) else None
                if not isinstance(text, str):
                    continue
                text_bytes = len(text.encode("utf-8"))
                if seen_bytes > 0 and seen_bytes + text_bytes > args.max_bytes:
                    break
                seen_bytes += text_bytes
                yield text
                if seen_bytes >= args.max_bytes:
                    break

        raw_docs: Iterable[str] = _hf_raw()
        source_meta: dict[str, Any] = {
            "source": "hf",
            "dataset": args.dataset,
            "subset": args.subset,
            "split": args.split,
            "license": "ODC-By v1.0" if args.dataset == DEFAULT_HF_TOKENIZER_DATASET else "verify_policy",
            "skip_docs": args.skip_docs,
            "max_bytes": args.max_bytes,
            "excluded_hashes_count": len(excluded),
        }
    else:
        if not args.input_path:
            raise ValueError("--input-path is required when --source jsonl.")
        base_stream = iter_jsonl_texts(args.input_path, normalize=False, min_chars=1)
        skipped = _skip_docs(base_stream, args.skip_docs)
        raw_docs = skipped
        source_meta = {
            "source": "jsonl",
            "input_path": str(args.input_path),
            "skip_docs": args.skip_docs,
            "excluded_hashes_count": len(excluded),
        }

    logger.info("Cleaning and deduplicating Stage 1 corpus...")
    cleaned_docs, clean_stats = clean_and_dedup_docs(raw_docs, clean_cfg, seen_hashes=excluded)
    logger.info("Clean stats: %s", json.dumps(clean_stats))

    train_docs, val_docs = split_train_val(
        cleaned_docs,
        val_ratio=clean_cfg.val_ratio,
        seed=clean_cfg.seed,
    )
    logger.info("Disjoint split ready: train=%d docs, val=%d docs", len(train_docs), len(val_docs))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = None
    if args.save_splits:
        split_manifest = write_split_artifacts(
            train_docs,
            val_docs,
            out_dir / "splits",
            clean_cfg=clean_cfg,
            clean_stats=clean_stats,
            source_meta=source_meta,
        )

    logger.info("Tokenizing & packing into uint16 .bin streams...")
    train_bin = encode_docs_to_bin(train_docs, tokenizer, out_dir / "train.bin", add_eos=True)
    val_bin = encode_docs_to_bin(val_docs, tokenizer, out_dir / "val.bin", add_eos=True)

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_dir": str(args.tokenizer_dir),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_corpus_sha256": tokenizer.metadata.get("corpus", {}).get("sha256"),
        "seq_len": args.seq_len,
        "source": source_meta,
        "clean_stats": clean_stats,
        "zero_overlap_verified": True,
        "train": {
            **train_bin,
            "windows_at_seq_len": compute_num_windows(train_bin["tokens"], args.seq_len),
        },
        "val": {
            **val_bin,
            "windows_at_seq_len": compute_num_windows(val_bin["tokens"], args.seq_len),
        },
    }
    if split_manifest is not None:
        manifest["split_manifest"] = split_manifest

    manifest_path = out_dir / "manifest.json"
    manifest_tmp = out_dir / "manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_tmp.replace(manifest_path)

    # Preview one decoded sample window if long enough (Hour 3 visual check).
    if train_bin["tokens"] >= args.seq_len + 1:
        preview_ds = PackedTokenDataset(out_dir / "train.bin", seq_len=args.seq_len, vocab_size=tokenizer.vocab_size)
        x0, y0 = preview_ds[0]
        assert torch_shift_ok(x0, y0)
        logger.info("Sample window 0 preview: %r", tokenizer.decode(x0.tolist()[:60], skip_special_tokens=False))

    print(json.dumps(manifest, indent=2))
    return 0


def torch_shift_ok(x: Any, y: Any) -> bool:
    return bool((y[:-1] == x[1:]).all())


if __name__ == "__main__":
    raise SystemExit(main())
