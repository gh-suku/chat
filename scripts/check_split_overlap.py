"""Automated exact & normalized n-gram leakage checker across dataset splits.

Verifies strict separation between Stage 1 pretraining validation/eval sets and
Stage 2 SFT train/val/test splits (RULES.md Rule 5 / ADR-006).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.tokenizer.normalize import normalize_text

_WORD_RE = re.compile(r"[a-z0-9']+")


def _canonical_exact(text: str) -> str:
    return " ".join(normalize_text(text).lower().split())


def _stable_digest8(text: str) -> bytes:
    """Process-deterministic 64-bit digest (never uses salted built-in ``hash()``)."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def _extract_ngrams(text: str, n: int) -> dict[bytes, str]:
    tokens = _WORD_RE.findall(normalize_text(text).lower())
    if len(tokens) < n:
        return {}
    out: dict[bytes, str] = {}
    for i in range(len(tokens) - n + 1):
        gram = " ".join(tokens[i : i + n])
        digest = _stable_digest8(gram)
        out.setdefault(digest, gram)
    return out


def _extract_record_views(obj: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return ``(exact_texts, ngram_texts)`` for either plain-doc or SFT JSONL rows.

    For SFT records, ``ngram_texts`` excludes standalone boilerplate ``instruction``
    when ``input`` is present so shared task headers (e.g. "Remove all grammatical
    errors from this text") do not trigger false positives while copied inputs or
    outputs are still caught.
    """
    exact_texts: list[str] = []
    ngram_texts: list[str] = []

    if isinstance(obj.get("text"), str) and obj["text"].strip():
        txt = obj["text"]
        exact_texts.append(txt)
        ngram_texts.append(txt)
        return exact_texts, ngram_texts

    inst = str(obj.get("instruction", "") or "").strip()
    inp = str(obj.get("input", "") or "").strip()
    out = str(obj.get("output", "") or "").strip()

    if inst or inp or out:
        full = f"{inst}\n{inp}\n{out}"
        exact_texts.append(full)
        if inp:
            exact_texts.append(inp)
            ngram_texts.append(inp)
        if out:
            exact_texts.append(out)
            ngram_texts.append(out)
        if not inp and inst:
            ngram_texts.append(inst)
    return exact_texts, ngram_texts


def _load_bin_docs(bin_path: str | Path, tokenizer_dir: str | Path) -> list[str]:
    """Decode EOS-delimited ``uint16`` pretraining ``.bin`` array back into document texts."""
    import numpy as np

    from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer

    tokenizer = PIXIRTokenizer.load(tokenizer_dir)
    eos_id = tokenizer.eos_token_id
    arr = np.fromfile(Path(bin_path), dtype=np.uint16)
    docs: list[str] = []
    start = 0
    eos_positions = np.flatnonzero(arr == eos_id)
    for pos in eos_positions:
        end = int(pos)
        if end > start:
            docs.append(tokenizer.decode(arr[start:end].tolist(), skip_special_tokens=True))
        start = end + 1
    if start < len(arr):
        docs.append(tokenizer.decode(arr[start:].tolist(), skip_special_tokens=True))
    return docs


def load_doc_fingerprints(
    docs: Iterable[str],
    *,
    label: str,
    ngram_size: int = 8,
    keep_ngram_samples: bool = True,
) -> dict[str, Any]:
    """Compute exact and normalized word n-gram hash sets for raw document strings."""
    if isinstance(ngram_size, bool) or ngram_size < 1:
        raise ValueError(f"ngram_size must be >= 1, got {ngram_size!r}.")
    exact_hashes: set[bytes] = set()
    ngram_hashes: set[bytes] = set()
    exact_examples: dict[bytes, str] = {}
    ngram_examples: dict[bytes, str] = {}
    records = 0

    for text in docs:
        records += 1
        canon = _canonical_exact(text)
        if canon:
            digest = _stable_digest8(canon)
            exact_hashes.add(digest)
            exact_examples.setdefault(digest, canon[:120])
        grams = _extract_ngrams(text, ngram_size)
        ngram_hashes.update(grams.keys())
        if keep_ngram_samples:
            for d, g in grams.items():
                ngram_examples.setdefault(d, g)

    return {
        "path": label,
        "records": records,
        "exact_hashes": exact_hashes,
        "ngram_hashes": ngram_hashes,
        "exact_examples": exact_examples,
        "ngram_examples": ngram_examples,
    }


def load_split_fingerprints(
    jsonl_path: str | Path,
    *,
    ngram_size: int = 8,
    keep_ngram_samples: bool = True,
) -> dict[str, Any]:
    """Compute exact and normalized word n-gram hash sets for a JSONL split."""
    if isinstance(ngram_size, bool) or ngram_size < 1:
        raise ValueError(f"ngram_size must be >= 1, got {ngram_size!r}.")

    exact_hashes: set[bytes] = set()
    ngram_hashes: set[bytes] = set()
    exact_examples: dict[bytes, str] = {}
    ngram_examples: dict[bytes, str] = {}
    records = 0

    path = Path(jsonl_path)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if not isinstance(obj, Mapping):
                raise ValueError(f"{path}:{line_no}: expected JSON object per line.")
            records += 1
            exact_views, ngram_views = _extract_record_views(obj)
            for view in exact_views:
                canon = _canonical_exact(view)
                if not canon:
                    continue
                digest = _stable_digest8(canon)
                exact_hashes.add(digest)
                exact_examples.setdefault(digest, canon[:120])
            for view in ngram_views:
                grams = _extract_ngrams(view, ngram_size)
                ngram_hashes.update(grams.keys())
                if keep_ngram_samples:
                    for d, g in grams.items():
                        ngram_examples.setdefault(d, g)

    return {
        "path": str(path),
        "records": records,
        "exact_hashes": exact_hashes,
        "ngram_hashes": ngram_hashes,
        "exact_examples": exact_examples,
        "ngram_examples": ngram_examples,
    }


def check_split_overlaps(
    named_splits: Mapping[str, str | Path],
    *,
    ngram_size: int = 8,
    max_ngram_overlaps: int = 0,
    max_samples: int = 5,
    extra_fingerprints: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Scan all pairs of named JSONL splits (plus optional precomputed splits) for leakage."""
    total_count = len(named_splits) + (len(extra_fingerprints) if extra_fingerprints else 0)
    if total_count < 2:
        raise ValueError("Need at least 2 named splits to check overlap.")
    if isinstance(max_ngram_overlaps, bool) or max_ngram_overlaps < 0:
        raise ValueError("max_ngram_overlaps must be >= 0.")

    fingerprints: dict[str, dict[str, Any]] = {
        name: load_split_fingerprints(path, ngram_size=ngram_size)
        for name, path in named_splits.items()
    }
    if extra_fingerprints:
        for name, fp in extra_fingerprints.items():
            if name in fingerprints:
                raise ValueError(f"Duplicate split name {name!r}.")
            fingerprints[name] = fp

    pairs: dict[str, dict[str, Any]] = {}
    passed = True
    for name_a, name_b in combinations(fingerprints.keys(), 2):
        fp_a = fingerprints[name_a]
        fp_b = fingerprints[name_b]
        exact_hit = fp_a["exact_hashes"] & fp_b["exact_hashes"]
        ngram_hit = fp_a["ngram_hashes"] & fp_b["ngram_hashes"]
        sample_matches = [
            fp_a["exact_examples"][d] for d in list(exact_hit)[:max_samples]
        ]
        sample_ngram_matches = [
            fp_a["ngram_examples"][d]
            for d in list(ngram_hit)[:max_samples]
            if d in fp_a["ngram_examples"]
        ]
        pair_ok = len(exact_hit) == 0 and len(ngram_hit) <= max_ngram_overlaps
        if not pair_ok:
            passed = False
        pairs[f"{name_a}__vs__{name_b}"] = {
            "passed": pair_ok,
            "exact_overlaps": len(exact_hit),
            "ngram_overlaps": len(ngram_hit),
            "sample_exact_matches": sample_matches,
            "sample_ngram_matches": sample_ngram_matches,
        }

    return {
        "passed": passed,
        "ngram_size": ngram_size,
        "max_ngram_overlaps": max_ngram_overlaps,
        "splits": {
            name: {
                "path": fp["path"],
                "records": fp["records"],
                "unique_exact": len(fp["exact_hashes"]),
                "unique_ngrams": len(fp["ngram_hashes"]),
            }
            for name, fp in fingerprints.items()
        },
        "pairs": pairs,
    }


def _parse_named_args(items: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH for --split, got {item!r}.")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Empty split name or path in {item!r}.")
        if name in parsed:
            raise ValueError(f"Duplicate split name {name!r}.")
        parsed[name] = path
    return parsed


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check exact & n-gram overlap across JSONL/.bin splits.")
    parser.add_argument(
        "--split",
        action="append",
        required=True,
        help="Split spec in NAME=PATH format (JSONL).",
    )
    parser.add_argument(
        "--split-bin",
        action="append",
        default=[],
        help="Optional pretraining uint16 .bin split in NAME=PATH format (requires --tokenizer-dir).",
    )
    parser.add_argument("--tokenizer-dir", default=None, help="Required when --split-bin is provided.")
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--max-ngram-overlaps", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=10)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    named = _parse_named_args(args.split)
    extra: dict[str, dict[str, Any]] = {}
    if args.split_bin:
        if not args.tokenizer_dir:
            raise ValueError("--tokenizer-dir is required when --split-bin is passed.")
        bin_named = _parse_named_args(args.split_bin)
        for name, path in bin_named.items():
            docs = _load_bin_docs(path, args.tokenizer_dir)
            extra[name] = load_doc_fingerprints(
                docs,
                label=path,
                ngram_size=args.ngram_size,
            )

    report = check_split_overlaps(
        named,
        ngram_size=args.ngram_size,
        max_ngram_overlaps=args.max_ngram_overlaps,
        max_samples=args.max_samples,
        extra_fingerprints=extra or None,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
