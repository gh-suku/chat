"""Pack tokenized documents into compact ``uint16`` binary token streams."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer

UINT16_MAX = int(np.iinfo(np.uint16).max)  # 65,535


def compute_num_windows(
    total_tokens: int,
    seq_len: int,
    *,
    stride: int | None = None,
) -> int:
    """Return number of ``(x, y)`` shifted causal LM windows of length ``seq_len``.

    Each window reads ``seq_len + 1`` contiguous tokens (``x = chunk[:-1]``,
    ``y = chunk[1:]``). With default ``stride = seq_len``, every input token is
    covered once: ``(total_tokens - 1) // seq_len``.
    """
    if isinstance(total_tokens, bool) or total_tokens < 0:
        raise ValueError(f"total_tokens must be >= 0, got {total_tokens!r}.")
    if isinstance(seq_len, bool) or seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len!r}.")
    step = seq_len if stride is None else stride
    if isinstance(step, bool) or step < 1:
        raise ValueError(f"stride must be >= 1, got {step!r}.")

    if total_tokens < seq_len + 1:
        return 0
    return ((total_tokens - (seq_len + 1)) // step) + 1


def encode_docs_to_bin(
    docs: Iterable[str],
    tokenizer: PIXIRTokenizer,
    output_path: str | Path,
    *,
    add_bos: bool = False,
    add_eos: bool = True,
) -> dict[str, Any]:
    """Tokenize documents into a continuous ``uint16`` binary stream with ``<EOS>`` separators.

    Writes atomically via a ``.tmp`` sibling file and computes SHA-256 over the
    emitted binary bytes. Requires ``tokenizer.vocab_size <= 65,536``.
    """
    if tokenizer.vocab_size > UINT16_MAX + 1:
        raise ValueError(
            f"Tokenizer vocab_size={tokenizer.vocab_size} exceeds uint16 capacity ({UINT16_MAX + 1})."
        )

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    hasher = hashlib.sha256()
    doc_count = 0
    token_count = 0
    max_token_id = 0
    file_bytes = 0

    with tmp_path.open("wb") as fh:
        for doc in docs:
            ids = tokenizer.encode(doc, add_bos=add_bos, add_eos=add_eos)
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            local_max = int(arr.max())
            if local_max >= tokenizer.vocab_size:
                raise ValueError(
                    f"Encoded token ID {local_max} out of range for vocab_size={tokenizer.vocab_size}."
                )
            raw = arr.tobytes()
            fh.write(raw)
            hasher.update(raw)
            doc_count += 1
            token_count += int(arr.size)
            file_bytes += len(raw)
            if local_max > max_token_id:
                max_token_id = local_max

    if token_count == 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError("No tokens produced from input documents; refusing to write empty .bin file.")

    tmp_path.replace(dest)
    return {
        "path": str(dest),
        "docs": doc_count,
        "tokens": token_count,
        "max_token_id": max_token_id,
        "dtype": "uint16",
        "file_bytes": file_bytes,
        "sha256": hasher.hexdigest(),
    }
