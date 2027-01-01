"""Manual causal multi-head self-attention with RoPE (no SDPA fusion yet)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from pixir.model.config import PIXIRConfig
from pixir.model.rope import RotaryEmbedding

PastKV = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented in explicit PyTorch ops.

    Tensor shape trace (batch ``B``, new tokens ``T``, past cached tokens ``P``,
    total key/value length ``T_kv = P + T``):
        1. ``x``            : ``[B, T, d_model]``
        2. ``w_q, w_k, w_v``: ``[B, T, d_model]`` -> split ``[B, n_heads, T, d_head]``
        3. ``RoPE(Q), (K)`` : ``[B, n_heads, T, d_head]`` at ``position_offset = P`` (``V`` unrotated)
        4. optional cat KV  : ``K, V -> [B, n_heads, T_kv, d_head]``
        5. ``Q @ K^T / √d`` : ``[B, n_heads, T, T_kv]``
        6. causal mask      : mask ``key_pos > query_pos`` to ``-inf``
        7. ``softmax(-1)``  : ``[B, n_heads, T, T_kv]`` (rows sum to 1.0)
        8. ``attn @ V``     : ``[B, n_heads, T, d_head]`` -> merge ``[B, T, d_model]``
        9. ``w_o`` + drop   : ``[B, T, d_model]``

    Note:
        ``past_kv`` / ``use_cache`` provides a clean Phase 2 hook; the dedicated
        pre-allocated ``KVCache`` engine arrives in Phase 5, and ``SDPA`` is
        benchmarked separately in Phase 9 (Rule 3).
    """

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.max_seq_len = config.max_seq_len
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.w_q = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.w_k = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.w_v = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.w_o = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(config.max_seq_len, config.d_head, base=config.rope_theta)

        # Lower-triangular boolean mask: True = allowed, False = future (masked out).
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def _validate_past_kv(self, past_kv: PastKV, batch_size: int) -> int:
        if not isinstance(past_kv, tuple) or len(past_kv) != 2:
            raise ValueError("past_kv must be a 2-tuple (past_k, past_v).")
        past_k, past_v = past_kv
        if past_k.ndim != 4 or past_v.ndim != 4 or past_k.shape != past_v.shape:
            raise ValueError(
                f"past_k and past_v must have matching 4D shape [B, n_heads, P, d_head], "
                f"got {tuple(past_k.shape)} and {tuple(past_v.shape)}."
            )
        if past_k.shape[0] != batch_size or past_k.shape[1] != self.n_heads or past_k.shape[3] != self.d_head:
            raise ValueError(
                f"past_kv expected shape [{batch_size}, {self.n_heads}, P, {self.d_head}], "
                f"got {tuple(past_k.shape)}."
            )
        return int(past_k.shape[2])

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: PastKV | None = None,
        use_cache: bool = False,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run causal multi-head self-attention on hidden states ``[B, T, d_model]``.

        Return values:
            - Default (``use_cache=False, return_attn_weights=False``): ``out``
            - ``use_cache=True, return_attn_weights=False``: ``(out, (k, v))``
            - ``use_cache=False, return_attn_weights=True``: ``(out, attn_weights)``
            - ``use_cache=True, return_attn_weights=True``: ``(out, (k, v), attn_weights)``
        """
        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, T, d_model], got {tuple(x.shape)}.")
        batch_size, seq_len, d_model = x.shape
        if batch_size < 1:
            raise ValueError("Batch size B must be >= 1.")
        if seq_len < 1:
            raise ValueError(f"Sequence length T must be >= 1, got {seq_len}.")
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}.")

        past_len = self._validate_past_kv(past_kv, batch_size) if past_kv is not None else 0
        total_kv_len = past_len + seq_len
        if total_kv_len > self.max_seq_len:
            raise ValueError(
                f"Attention context overflow: past_len={past_len} + T={seq_len} "
                f"exceeds max_seq_len={self.max_seq_len}."
            )

        # 1. Project Q, K, V and split into heads: [B, n_heads, T, d_head]
        q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # 2. Apply RoPE to Q and K only (never V) using position offset = past_len.
        q = self.rope(q, position_offset=past_len)
        k = self.rope(k, position_offset=past_len)

        # 3. Concatenate cached past K, V when decoding incrementally.
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        # 4. Scaled dot-product scores: [B, n_heads, T, T_kv]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 5. Apply shifted lower-triangular causal mask (future keys -> -inf).
        mask_slice = self.causal_mask[past_len : past_len + seq_len, :total_kv_len]
        scores = scores.masked_fill(~mask_slice.unsqueeze(0).unsqueeze(0), float("-inf"))

        # 6. Softmax in float32 for numerical stability in reduced precision.
        attn_weights = torch.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
        attn_dropped = self.attn_dropout(attn_weights)

        # 7. Weighted value sum, merge heads, and output projection.
        ctx = torch.matmul(attn_dropped, v)  # [B, n_heads, T, d_head]
        ctx = ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.resid_dropout(self.w_o(ctx))

        if use_cache and return_attn_weights:
            return out, (k, v), attn_weights
        if use_cache:
            return out, (k, v)
        if return_attn_weights:
            return out, attn_weights
        return out
