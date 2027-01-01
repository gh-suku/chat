"""PyTorch SFT dataset with assistant-only loss masking (``ignore_index = -100``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import Dataset

from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.chat_format import (
    ASSISTANT_MARKER,
    format_assistant_segment,
    format_prompt_prefix,
)

IGNORE_INDEX = -100
OverflowPolicy = Literal["truncate_prompt", "drop"]


def encode_sft_example(
    instruction: str,
    user_input: str,
    assistant_output: str,
    tokenizer: PIXIRTokenizer,
    *,
    max_seq_len: int = 512,
    ignore_index: int = IGNORE_INDEX,
    truncate_prompt: bool = True,
) -> dict[str, Any]:
    """Tokenize one SFT example into shift-by-1 ``(input_ids, labels)`` with assistant-only loss.

    Layout before shifting (length ``L <= max_seq_len + 1``):
        ``full = [BOS] + prompt_content_ids + assistant_content_ids + [EOS]``

    After shifting by 1 and padding to ``max_seq_len``:
        - ``input_ids = full_padded[:-1]``
        - ``labels    = full_padded[1:]``
        - All prompt-prediction positions (``0 .. len(prompt_ids) - 2``) and all
          post-``<EOS>`` padding positions are set to ``ignore_index`` (``-100``).
        - Every assistant token **including ``<EOS>``** remains unmasked.

    When ``len(full) > max_seq_len + 1`` and ``truncate_prompt=True``, the prompt
    body is truncated while preserving ``<BOS>``, the ``\\nAssistant:`` marker,
    and 100% of ``assistant_ids`` (including ``<EOS>``). Raises ``ValueError`` if
    the assistant target alone exceeds ``max_seq_len`` (never drops target silently).
    """
    if isinstance(max_seq_len, bool) or max_seq_len < 4:
        raise ValueError(f"max_seq_len must be >= 4, got {max_seq_len!r}.")

    prompt_prefix = format_prompt_prefix(instruction, user_input)
    assistant_seg = format_assistant_segment(assistant_output)

    prompt_body_ids = tokenizer.encode(prompt_prefix, truncate=False)
    assistant_content_ids = tokenizer.encode(assistant_seg, truncate=False)
    assistant_ids = [*assistant_content_ids, tokenizer.eos_token_id]

    if len(assistant_ids) > max_seq_len:
        raise ValueError(
            f"Assistant target length {len(assistant_ids)} (incl. <EOS>) exceeds "
            f"max_seq_len={max_seq_len}; refusing to silently truncate target."
        )

    prompt_ids = [tokenizer.bos_token_id, *prompt_body_ids]
    max_total_len = max_seq_len + 1
    truncated = False

    if len(prompt_ids) + len(assistant_ids) > max_total_len:
        if not truncate_prompt:
            raise ValueError(
                f"Total SFT length {len(prompt_ids) + len(assistant_ids)} exceeds "
                f"max_seq_len+1={max_total_len} with truncate_prompt=False."
            )
        prompt_budget = max_total_len - len(assistant_ids)
        marker_ids = tokenizer.encode(ASSISTANT_MARKER, truncate=False)
        if prompt_budget <= 1 + len(marker_ids):
            # Extremely tight budget: preserve <BOS> and as much trailing delimiter as fits.
            keep_tail = prompt_budget - 1
            tail = prompt_ids[-keep_tail:] if keep_tail > 0 else []
            prompt_ids = [tokenizer.bos_token_id, *tail]
        else:
            head_budget = prompt_budget - 1 - len(marker_ids)
            body_without_marker = (
                prompt_body_ids[: -len(marker_ids)]
                if len(prompt_body_ids) >= len(marker_ids)
                else prompt_body_ids
            )
            prompt_ids = [
                tokenizer.bos_token_id,
                *body_without_marker[:head_budget],
                *marker_ids,
            ]
        truncated = True

    full = prompt_ids + assistant_ids
    pad_count = max_total_len - len(full)
    full_padded = full + [tokenizer.pad_token_id] * pad_count

    input_ids = full_padded[:-1]
    labels = full_padded[1:]

    # Mask all prompt-token targets (indices 0 .. len(prompt_ids) - 2).
    prompt_target_end = len(prompt_ids) - 1
    for i in range(prompt_target_end):
        labels[i] = ignore_index

    # Mask everything after <EOS> (indices len(full) - 1 .. max_seq_len - 1).
    eos_label_idx = len(full) - 2
    for i in range(eos_label_idx + 1, max_seq_len):
        labels[i] = ignore_index

    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "assistant_len": len(assistant_ids),
        "eos_label_idx": eos_label_idx,
        "truncated_prompt": truncated,
    }


def load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL SFT records from disk."""
    records: list[dict[str, Any]] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if not isinstance(obj, Mapping):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object per line.")
            records.append(dict(obj))
    return records


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """In-memory tokenized SFT dataset yielding ``(input_ids, labels)`` long tensors."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        tokenizer: PIXIRTokenizer,
        *,
        max_seq_len: int = 512,
        overflow_policy: OverflowPolicy = "truncate_prompt",
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if overflow_policy not in {"truncate_prompt", "drop"}:
            raise ValueError(
                f"Unsupported overflow_policy {overflow_policy!r}; expected 'truncate_prompt' or 'drop'."
            )
        if not records:
            raise ValueError("SFTDataset requires at least 1 record.")

        self.max_seq_len = max_seq_len
        self.ignore_index = ignore_index
        self.overflow_policy = overflow_policy

        items: list[tuple[torch.Tensor, torch.Tensor]] = []
        stats = {
            "input_records": len(records),
            "kept_records": 0,
            "truncated_prompt": 0,
            "dropped_overflow": 0,
            "assistant_tokens": 0,
            "total_slots": 0,
        }

        for rec in records:
            inst = str(rec.get("instruction", ""))
            inp = str(rec.get("input", ""))
            out = str(rec.get("output", ""))
            try:
                encoded = encode_sft_example(
                    inst,
                    inp,
                    out,
                    tokenizer,
                    max_seq_len=max_seq_len,
                    ignore_index=ignore_index,
                    truncate_prompt=(overflow_policy == "truncate_prompt"),
                )
            except ValueError:
                if overflow_policy == "drop":
                    stats["dropped_overflow"] += 1
                    continue
                raise

            if encoded["truncated_prompt"]:
                stats["truncated_prompt"] += 1
            x = torch.tensor(encoded["input_ids"], dtype=torch.long)
            y = torch.tensor(encoded["labels"], dtype=torch.long)
            items.append((x, y))
            stats["kept_records"] += 1
            stats["assistant_tokens"] += int(encoded["assistant_len"])
            stats["total_slots"] += max_seq_len

        if not items:
            raise ValueError("All SFT records were dropped by overflow_policy='drop'.")

        self._items = items
        self.stats = stats

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        tokenizer: PIXIRTokenizer,
        *,
        max_seq_len: int = 512,
        overflow_policy: OverflowPolicy = "truncate_prompt",
        ignore_index: int = IGNORE_INDEX,
    ) -> SFTDataset:
        """Load and tokenize an SFT JSONL split file directly."""
        return cls(
            load_sft_jsonl(jsonl_path),
            tokenizer,
            max_seq_len=max_seq_len,
            overflow_policy=overflow_policy,
            ignore_index=ignore_index,
        )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._items[idx]
