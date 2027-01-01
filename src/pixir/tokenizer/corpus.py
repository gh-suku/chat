"""Streaming and local corpus loaders for PIXIR tokenizer training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from pixir.tokenizer.normalize import DEFAULT_NORM_FORM, NormForm, normalize_text

DEFAULT_HF_TOKENIZER_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_HF_TOKENIZER_SUBSET = "sample-10BT"
DEFAULT_TOKENIZER_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB


def _validate_limits(min_chars: int, max_bytes: int | None) -> None:
    if isinstance(min_chars, bool) or min_chars < 1:
        raise ValueError(f"min_chars must be >= 1, got {min_chars!r}.")
    if max_bytes is not None and (isinstance(max_bytes, bool) or max_bytes <= 0):
        raise ValueError(f"max_bytes must be > 0 when set, got {max_bytes!r}.")


def iter_text_file(
    path: str | Path,
    *,
    normalize: bool = True,
    norm_form: NormForm = DEFAULT_NORM_FORM,
    min_chars: int = 1,
    max_bytes: int | None = None,
) -> Iterator[str]:
    """Yield UTF-8 lines from a plain text corpus file within an optional byte cap."""
    _validate_limits(min_chars, max_bytes)
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")

    seen_bytes = 0
    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            doc = normalize_text(line, form=norm_form) if normalize else line.strip("\r\n")
            if len(doc) < min_chars:
                continue
            doc_bytes = len(doc.encode("utf-8"))
            if max_bytes is not None and seen_bytes > 0 and seen_bytes + doc_bytes > max_bytes:
                break
            seen_bytes += doc_bytes
            yield doc
            if max_bytes is not None and seen_bytes >= max_bytes:
                break


def iter_jsonl_texts(
    path: str | Path,
    *,
    text_key: str = "text",
    normalize: bool = True,
    norm_form: NormForm = DEFAULT_NORM_FORM,
    min_chars: int = 1,
    max_bytes: int | None = None,
) -> Iterator[str]:
    """Yield documents from a JSONL file using ``text_key`` within an optional byte cap."""
    _validate_limits(min_chars, max_bytes)
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL corpus file not found: {file_path}")

    seen_bytes = 0
    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, Mapping) or not isinstance(record.get(text_key), str):
                raise ValueError(
                    f"Line {line_no} in {file_path} must be a JSON object with string field {text_key!r}."
                )
            raw_text = record[text_key]
            doc = normalize_text(raw_text, form=norm_form) if normalize else raw_text
            if len(doc) < min_chars:
                continue
            doc_bytes = len(doc.encode("utf-8"))
            if max_bytes is not None and seen_bytes > 0 and seen_bytes + doc_bytes > max_bytes:
                break
            seen_bytes += doc_bytes
            yield doc
            if max_bytes is not None and seen_bytes >= max_bytes:
                break


def iter_hf_streaming_texts(
    dataset_name: str = DEFAULT_HF_TOKENIZER_DATASET,
    subset: str | None = DEFAULT_HF_TOKENIZER_SUBSET,
    split: str = "train",
    *,
    text_key: str = "text",
    max_bytes: int = DEFAULT_TOKENIZER_MAX_BYTES,
    min_chars: int = 20,
    normalize: bool = True,
    norm_form: NormForm = DEFAULT_NORM_FORM,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> Iterator[str]:
    """Stream normalized documents from a Hugging Face dataset up to ``max_bytes``.

    Accepts an injectable ``dataset_loader`` so unit tests run completely offline.
    """
    _validate_limits(min_chars, max_bytes)
    if dataset_loader is None:
        from datasets import load_dataset

        stream = load_dataset(dataset_name, name=subset, split=split, streaming=True)
    else:
        stream = dataset_loader(dataset_name, name=subset, split=split, streaming=True)

    seen_bytes = 0
    for row in stream:
        raw_text = row.get(text_key) if isinstance(row, Mapping) else None
        if not isinstance(raw_text, str):
            continue
        doc = normalize_text(raw_text, form=norm_form) if normalize else raw_text
        if len(doc) < min_chars:
            continue
        doc_bytes = len(doc.encode("utf-8"))
        if seen_bytes > 0 and seen_bytes + doc_bytes > max_bytes:
            break
        seen_bytes += doc_bytes
        yield doc
        if seen_bytes >= max_bytes:
            break


def write_corpus_jsonl(
    texts: Iterable[str],
    output_path: str | Path,
    *,
    text_key: str = "text",
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Write documents to a UTF-8 JSONL file atomically and return manifest stats."""
    if max_bytes is not None and (isinstance(max_bytes, bool) or max_bytes <= 0):
        raise ValueError(f"max_bytes must be > 0 when set, got {max_bytes!r}.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    hasher = hashlib.sha256()
    docs = 0
    total_text_bytes = 0

    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        for doc in texts:
            doc_bytes = len(doc.encode("utf-8"))
            if max_bytes is not None and total_text_bytes > 0 and total_text_bytes + doc_bytes > max_bytes:
                break
            line = json.dumps({text_key: doc}, ensure_ascii=False) + "\n"
            encoded = line.encode("utf-8")
            fh.write(line)
            hasher.update(encoded)
            docs += 1
            total_text_bytes += doc_bytes
            if max_bytes is not None and total_text_bytes >= max_bytes:
                break

    tmp_path.replace(dest)
    return {
        "path": str(dest),
        "docs": docs,
        "text_bytes": total_text_bytes,
        "sha256": hasher.hexdigest(),
    }
