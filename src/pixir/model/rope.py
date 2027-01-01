"""Rotary Positional Embeddings (RoPE) implemented from scratch in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_rope_cache(
    max_seq_len: int,
    d_head: int,
    base: float = 10000.0,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute non-trainable RoPE ``cos`` and ``sin`` tables.

    For head dimension ``d_head`` (must be even), splits dimensions into
    ``d_head // 2`` 2D rotation pairs with inverse frequencies:
        ``inv_freq[i] = base ** (-2 * i / d_head)``
    and angles ``theta[m, i] = m * inv_freq[i]`` for positions ``0..max_seq_len-1``.

    Returns:
        Tuple ``(cos, sin)``, each of shape ``[max_seq_len, d_head // 2]`` with
        ``requires_grad=False`` (0 trainable parameters).
    """
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 1:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}.")
    if isinstance(d_head, bool) or not isinstance(d_head, int) or d_head < 2 or d_head % 2 != 0:
        raise ValueError(f"d_head must be an even int >= 2, got {d_head!r}.")
    if isinstance(base, bool) or not isinstance(base, (int, float)) or base <= 0.0:
        raise ValueError(f"base must be > 0, got {base!r}.")

    # Compute angles in float32 for accurate high-position trigonometric values.
    half_dim = d_head // 2
    pair_indices = torch.arange(half_dim, device=device, dtype=torch.float32)
    inv_freq = float(base) ** (-2.0 * pair_indices / float(d_head))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [max_seq_len, d_head // 2]

    cos = torch.cos(angles).to(dtype=dtype).requires_grad_(False)
    sin = torch.sin(angles).to(dtype=dtype).requires_grad_(False)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
) -> torch.Tensor:
    """Apply RoPE 2D pair rotations to ``Q`` or ``K`` tensor ``[B, n_heads, T, d_head]``.

    Rotation per pair ``(x_{2i}, x_{2i+1})`` at position ``m = position_offset + t``:
        ``x'_{2i}   = x_{2i} * cos(m * w_i) - x_{2i+1} * sin(m * w_i)``
        ``x'_{2i+1} = x_{2i} * sin(m * w_i) + x_{2i+1} * cos(m * w_i)``

    Supports both prefill (``position_offset=0, T >= 1``) and cached decode
    (``position_offset=past_len, T=1``).
    """
    if x.ndim != 4:
        raise ValueError(
            f"x must have 4D shape [B, n_heads, T, d_head], got {tuple(x.shape)}."
        )
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        raise ValueError(
            f"cos and sin must be matching 2D tensors [max_seq_len, d_head // 2], "
            f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}."
        )
    max_seq_len, half_dim = cos.shape
    _, _, seq_len, d_head = x.shape
    if d_head != half_dim * 2:
        raise ValueError(
            f"d_head mismatch: x has d_head={d_head}, cache expects {half_dim * 2}."
        )
    if isinstance(position_offset, bool) or not isinstance(position_offset, int) or position_offset < 0:
        raise ValueError(f"position_offset must be a non-negative int, got {position_offset!r}.")
    if seq_len < 1:
        raise ValueError(f"Sequence length T must be >= 1, got {seq_len}.")
    if position_offset + seq_len > max_seq_len:
        raise ValueError(
            f"RoPE position overflow: offset={position_offset} + T={seq_len} "
            f"exceeds max_seq_len={max_seq_len}."
        )

    compute_dtype = (
        torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    )
    cos_slice = cos[position_offset : position_offset + seq_len].to(
        device=x.device, dtype=compute_dtype
    )
    sin_slice = sin[position_offset : position_offset + seq_len].to(
        device=x.device, dtype=compute_dtype
    )
    # Broadcast across batch and heads: [1, 1, T, d_head // 2]
    cos_b = cos_slice.unsqueeze(0).unsqueeze(0)
    sin_b = sin_slice.unsqueeze(0).unsqueeze(0)

    x_work = x.to(dtype=compute_dtype)
    x_even = x_work[..., 0::2]
    x_odd = x_work[..., 1::2]

    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b

    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return rotated.to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    """Non-trainable RoPE buffer module that moves cleanly across devices."""

    def __init__(self, max_seq_len: int, d_head: int, base: float = 10000.0) -> None:
        super().__init__()
        cos, sin = build_rope_cache(max_seq_len, d_head, base=base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.max_seq_len = max_seq_len
        self.d_head = d_head
        self.base = float(base)

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        return apply_rope(x, self.cos, self.sin, position_offset=position_offset)
