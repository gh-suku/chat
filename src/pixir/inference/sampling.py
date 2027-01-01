"""Deterministic and stochastic token sampling primitives for PIXIR inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SamplingConfig:
    """Validated decoding configuration for autoregressive generation.

    Note:
        ``penalize_prompt`` defaults to ``False`` (Phase 4 finding): penalizing
        prompt tokens suppresses valid copying during grammar correction,
        simplification, and rewriting tasks.
    """

    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    penalize_prompt: bool = False
    do_sample: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be a non-negative int, got {self.max_new_tokens!r}.")
        if isinstance(self.temperature, bool) or self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature!r}.")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError(f"top_k must be a non-negative int, got {self.top_k!r}.")
        if isinstance(self.top_p, bool) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p!r}.")
        if isinstance(self.repetition_penalty, bool) or self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {self.repetition_penalty!r}."
            )
        if not isinstance(self.penalize_prompt, bool):
            raise ValueError("penalize_prompt must be a bool.")
        if not isinstance(self.do_sample, bool):
            raise ValueError("do_sample must be a bool.")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError(f"seed must be a non-negative int or None, got {self.seed!r}.")


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: Sequence[int] | torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply Hugging Face-style repetition penalty without mutating ``logits``.

    For each unique seen token ID ``i``:
        - if ``logit[i] > 0``: ``logit[i] /= penalty``
        - else: ``logit[i] *= penalty``
    """
    if isinstance(penalty, bool) or penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {penalty!r}.")
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [V], got shape {tuple(logits.shape)}.")
    out = logits.detach().float().clone()
    if penalty == 1.0:
        return out

    raw_ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
    vocab_size = out.size(0)
    unique_ids = sorted({int(t) for t in raw_ids if 0 <= int(t) < vocab_size})
    if not unique_ids:
        return out

    idx = torch.tensor(unique_ids, dtype=torch.long, device=out.device)
    vals = out[idx]
    out[idx] = torch.where(vals > 0.0, vals / penalty, vals * penalty)
    return out


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale 1D ``logits`` by ``1 / temperature`` without mutating input."""
    if isinstance(temperature, bool) or temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature!r}.")
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [V], got shape {tuple(logits.shape)}.")
    return logits.detach().float() / float(temperature)


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask logits outside the ``top_k`` highest entries to ``-inf``."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative int, got {top_k!r}.")
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [V], got shape {tuple(logits.shape)}.")
    out = logits.detach().float().clone()
    if top_k == 0 or top_k >= out.size(0):
        return out
    kth_values = torch.topk(out, k=top_k).values
    threshold = kth_values[-1]
    out[out < threshold] = float("-inf")
    return out


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filter: keep the smallest top set whose cumulative prob >= ``top_p``."""
    if isinstance(top_p, bool) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p!r}.")
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [V], got shape {tuple(logits.shape)}.")
    out = logits.detach().float().clone()
    if top_p == 1.0:
        return out

    sorted_logits, sorted_indices = torch.sort(out, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Shift right: remove tokens strictly after cumulative mass already reached top_p.
    remove_mask = (cumulative_probs - sorted_probs) >= top_p
    remove_mask[0] = False  # Always retain the highest-probability token.

    sorted_logits[remove_mask] = float("-inf")
    out.fill_(float("-inf"))
    out.scatter_(0, sorted_indices, sorted_logits)
    return out


def compute_filtered_probs(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    *,
    seen_token_ids: Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return normalized FP32 next-token probability distribution after all filters."""
    row = logits.squeeze(0) if logits.ndim == 2 and logits.size(0) == 1 else logits
    if row.ndim != 1:
        raise ValueError(f"Expected logits shape [V] or [1, V], got {tuple(logits.shape)}.")
    row = row.detach().float()
    if not torch.isfinite(row).all():
        if not torch.isfinite(row).any():
            raise RuntimeError("Cannot sample from all-non-finite logits.")

    if cfg.repetition_penalty > 1.0 and seen_token_ids is not None:
        row = apply_repetition_penalty(row, seen_token_ids, cfg.repetition_penalty)

    if not cfg.do_sample or cfg.temperature == 0.0 or cfg.top_k == 1:
        probs = torch.zeros_like(row)
        probs[int(torch.argmax(row).item())] = 1.0
        return probs

    row = apply_temperature(row, cfg.temperature)
    if cfg.top_k > 0:
        row = apply_top_k(row, cfg.top_k)
    if cfg.top_p < 1.0:
        row = apply_top_p(row, cfg.top_p)

    probs = F.softmax(row, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        raise RuntimeError("Filtered sampling probabilities became invalid/non-finite.")
    return probs


def sample_next_token(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    *,
    seen_token_ids: Sequence[int] | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Select the next token ID from ``logits`` ([V] or [1, V]) using ``cfg``."""
    if not cfg.do_sample or cfg.temperature == 0.0 or cfg.top_k == 1:
        row = logits.squeeze(0) if logits.ndim == 2 and logits.size(0) == 1 else logits
        if row.ndim != 1:
            raise ValueError(f"Expected logits shape [V] or [1, V], got {tuple(logits.shape)}.")
        row = row.detach().float()
        if not torch.isfinite(row).any():
            raise RuntimeError("Cannot sample from all-non-finite logits.")
        if cfg.repetition_penalty > 1.0 and seen_token_ids is not None:
            row = apply_repetition_penalty(row, seen_token_ids, cfg.repetition_penalty)
        return int(torch.argmax(row).item())

    probs = compute_filtered_probs(logits, cfg, seen_token_ids=seen_token_ids)
    # Use CPU multinomial if generator is a CPU generator for cross-device safety.
    if generator is not None and generator.device != probs.device:
        choice = int(torch.multinomial(probs.cpu(), num_samples=1, generator=generator).item())
    else:
        choice = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return choice
