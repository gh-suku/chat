"""Validation loss, perplexity, and simple greedy sampling helpers for training."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer


def evaluate_model(
    model: PIXIRModel,
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str | torch.device = "cpu",
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = None,
    ignore_index: int = -100,
) -> dict[str, float]:
    """Compute token-weighted validation cross-entropy loss and perplexity without mutating state.

    Restores ``model.training`` in a ``finally`` block even if evaluation fails.
    """
    if max_batches is not None and (isinstance(max_batches, bool) or max_batches < 1):
        raise ValueError(f"max_batches must be >= 1 when set, got {max_batches!r}.")

    dev = torch.device(device)
    was_training = model.training
    use_amp = autocast_dtype is not None and dev.type == "cuda"

    total_loss_sum = 0.0
    total_tokens = 0
    batches = 0

    try:
        model.eval()
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(val_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                valid_tokens = int((y != ignore_index).sum().item())
                if valid_tokens == 0:
                    continue

                if use_amp:
                    with torch.amp.autocast(device_type=dev.type, dtype=autocast_dtype):
                        _, loss = model(x, targets=y, ignore_index=ignore_index)
                else:
                    _, loss = model(x, targets=y, ignore_index=ignore_index)

                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite validation loss at batch {batch_idx}: {loss!r}")

                total_loss_sum += float(loss.item()) * valid_tokens
                total_tokens += valid_tokens
                batches += 1
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Cannot evaluate model: zero valid target tokens seen.")

    val_loss = total_loss_sum / float(total_tokens)
    perplexity = math.exp(val_loss) if val_loss <= 80.0 else float("inf")
    return {
        "val_loss": val_loss,
        "perplexity": perplexity,
        "batches": float(batches),
        "tokens": float(total_tokens),
    }


def generate_greedy_sample(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    device: str | torch.device = "cpu",
) -> str:
    """Generate a short deterministic greedy continuation for training diagnostics.

    Empty prompts seed generation with ``<BOS>``. Always restores ``model.training``.
    (Full sampling and KV-cached engine arrive in Phase 5.)
    """
    if isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens!r}.")

    dev = torch.device(device)
    max_ctx = model.config.max_seq_len
    prompt_ids = tokenizer.encode(prompt, max_length=max_ctx, truncate=True) if prompt else []
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_token_id]

    if max_new_tokens == 0:
        return tokenizer.decode(prompt_ids, skip_special_tokens=True)

    was_training = model.training
    seq = list(prompt_ids)
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Sliding tail guard keeps input strictly <= max_seq_len.
                ctx = seq[-max_ctx:]
                x = torch.tensor([ctx], dtype=torch.long, device=dev)
                logits, _ = model(x)
                next_id = int(torch.argmax(logits[0, -1, :]).item())
                if next_id == tokenizer.eos_token_id:
                    break
                seq.append(next_id)
    finally:
        model.train(was_training)

    return tokenizer.decode(seq, skip_special_tokens=True)
