"""Token efficiency, UNK rate, and subword-split analyzer for PIXIR tokenizers."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.tokenizer.corpus import iter_jsonl_texts
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer

DEFAULT_PROBE_SUITES: dict[str, list[str]] = {
    "grammar": [
        "Fix the grammar: i has a apple.",
        "Correct this sentence: she dont like going too school yesterday.",
        "Their going to meet us at the park later today.",
        "Please rewrite: me and him finished the report quickly.",
    ],
    "chat": [
        "Hello! How are you doing today?",
        "Thanks a lot for helping me draft that short message.",
        "Can you explain that again in simpler words, please?",
        "Sure, let me know when you are ready to start.",
    ],
    "qa": [
        "Explain gravity simply in two sentences.",
        "Why is the sky blue during the day?",
        "What is the difference between affect and effect?",
        "How does caching make software faster without changing correctness?",
    ],
    "unicode_edge": [
        "Café résumé naïve — smart “quotes” and dashes stay intact!",
        "Price: $19.99 (10% off) on 2027-01-01.\n\nSecond paragraph here. 👩‍💻",
        "Symbols: § ¶ € £ ™ ≈ ≠ ∑ √",
    ],
}


def compute_text_metrics(tokenizer: PIXIRTokenizer, text: str) -> dict[str, Any]:
    """Compute token efficiency, UNK count, round-trip fidelity, and subword pieces."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}.")

    ids = tokenizer.encode(text)
    pieces = list(tokenizer.backend.encode(text).tokens) if text else []
    chars = len(text)
    words = len(text.split())
    tokens = len(ids)
    unk_count = sum(1 for tok_id in ids if tok_id == tokenizer.unk_token_id)
    roundtrip_ok = tokenizer.decode(ids) == text

    return {
        "text": text,
        "chars": chars,
        "words": words,
        "tokens": tokens,
        "unk_count": unk_count,
        "chars_per_token": (chars / tokens) if tokens > 0 else 0.0,
        "tokens_per_word": (tokens / words) if words > 0 else 0.0,
        "unk_rate": (unk_count / tokens) if tokens > 0 else 0.0,
        "roundtrip_ok": roundtrip_ok,
        "pieces": pieces,
    }


def _aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_chars = sum(int(r["chars"]) for r in records)
    total_words = sum(int(r["words"]) for r in records)
    total_tokens = sum(int(r["tokens"]) for r in records)
    total_unks = sum(int(r["unk_count"]) for r in records)
    all_roundtrip_ok = all(bool(r["roundtrip_ok"]) for r in records)
    return {
        "samples": len(records),
        "total_chars": total_chars,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "total_unks": total_unks,
        "chars_per_token": (total_chars / total_tokens) if total_tokens > 0 else 0.0,
        "tokens_per_word": (total_tokens / total_words) if total_words > 0 else 0.0,
        "unk_rate": (total_unks / total_tokens) if total_tokens > 0 else 0.0,
        "all_roundtrip_ok": all_roundtrip_ok,
    }


def analyze_corpus(
    tokenizer: PIXIRTokenizer,
    suites: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Analyze tokenization efficiency across named sample suites."""
    active_suites = DEFAULT_PROBE_SUITES if suites is None else suites
    if not active_suites:
        raise ValueError("Probe suites must not be empty.")

    categories: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []

    for cat_name, texts in active_suites.items():
        records = [compute_text_metrics(tokenizer, text) for text in texts]
        categories[cat_name] = {
            "summary": _aggregate_records(records),
            "samples": records,
        }
        all_records.extend(records)

    return {
        "vocab_size": tokenizer.vocab_size,
        "special_token_ids": tokenizer.special_token_ids,
        "overall": _aggregate_records(all_records),
        "categories": categories,
    }


def format_report(report: Mapping[str, Any], *, max_pieces: int = 24) -> str:
    """Format an analysis report into readable text with subword split previews."""
    lines: list[str] = [
        f"PIXIR Tokenizer Analysis (vocab_size={report['vocab_size']})",
        f"Special IDs: {report['special_token_ids']}",
        "",
        "| Category | Samples | Tokens | Words | Chars/Tok | Toks/Word | UNK Rate | Round-Trip |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for name, cat in report["categories"].items():
        s = cat["summary"]
        lines.append(
            f"| {name} | {s['samples']} | {s['total_tokens']} | {s['total_words']} | "
            f"{s['chars_per_token']:.2f} | {s['tokens_per_word']:.2f} | "
            f"{s['unk_rate'] * 100:.2f}% | {'OK' if s['all_roundtrip_ok'] else 'FAIL'} |"
        )
    ov = report["overall"]
    lines.append(
        f"| **overall** | **{ov['samples']}** | **{ov['total_tokens']}** | **{ov['total_words']}** | "
        f"**{ov['chars_per_token']:.2f}** | **{ov['tokens_per_word']:.2f}** | "
        f"**{ov['unk_rate'] * 100:.2f}%** | **{'OK' if ov['all_roundtrip_ok'] else 'FAIL'}** |"
    )

    lines.append("")
    lines.append("Sample Subword Splits:")
    for name, cat in report["categories"].items():
        lines.append(f"[{name}]")
        for sample in cat["samples"][:2]:
            pieces = sample["pieces"]
            shown = pieces[:max_pieces]
            suffix = f" ... (+{len(pieces) - max_pieces} more)" if len(pieces) > max_pieces else ""
            lines.append(f"  - ({sample['tokens']} toks) {sample['text']!r}")
            lines.append(f"    -> {shown}{suffix}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze PIXIR tokenizer efficiency and splits.")
    parser.add_argument("--tokenizer-dir", required=True, help="Directory with tokenizer.json & config.")
    parser.add_argument(
        "--jsonl-path",
        default=None,
        help="Optional JSONL corpus file to benchmark additional real-document slices.",
    )
    parser.add_argument("--max-docs", type=int, default=50, help="Max docs read from --jsonl-path.")
    parser.add_argument("--tail-offset", type=int, default=0, help="Skip first N docs in --jsonl-path.")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for tokenizer analysis."""
    args = _build_arg_parser().parse_args(argv)
    if args.max_docs < 1:
        raise ValueError(f"--max-docs must be >= 1, got {args.max_docs}.")
    if args.tail_offset < 0:
        raise ValueError(f"--tail-offset must be >= 0, got {args.tail_offset}.")

    tokenizer = PIXIRTokenizer.load(args.tokenizer_dir)
    suites: dict[str, list[str]] = {k: list(v) for k, v in DEFAULT_PROBE_SUITES.items()}

    if args.jsonl_path:
        extra_docs: list[str] = []
        for idx, doc in enumerate(iter_jsonl_texts(args.jsonl_path, normalize=False, min_chars=20)):
            if idx < args.tail_offset:
                continue
            extra_docs.append(doc)
            if len(extra_docs) >= args.max_docs:
                break
        if not extra_docs:
            raise ValueError(f"No documents collected from {args.jsonl_path}.")
        suites["corpus_sample"] = extra_docs

    report = analyze_corpus(tokenizer, suites)
    print(format_report(report))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
