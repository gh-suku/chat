"""Manual causal multi-head self-attention with RoPE (no SDPA fusion yet)."""

from __future__ import annotations

import math

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixir.model.config import PIXIRConfig
from pixir.model.rope import RotaryEmbedding

if TYPE_CHECKING:
    from pixir.inference.kv_cache import KVCache

PastKV = tuple[torch.Tensor, torch.Tensor]
VALID_ATTN_BACKENDS = frozenset({"manual", "sdpa"})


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
        self.attn_dropout_p = float(config.dropout)
        # Keep manual explicit-matmul attention as default per Rule 3.
        self.attn_backend: str = "manual"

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

    def set_attn_backend(self, backend: str) -> None:
        """Switch attention backend between ``'manual'`` (default) and ``'sdpa'`` (Phase 9)."""
        if backend not in VALID_ATTN_BACKENDS:
            raise ValueError(
                f"Unsupported attn_backend {backend!r}; expected one of {sorted(VALID_ATTN_BACKENDS)}."
            )
        self.attn_backend = backend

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
        kv_cache: KVCache | None = None,
        layer_idx: int | None = None,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run causal multi-head self-attention on hidden states ``[B, T, d_model]``.

        Supports either the Phase 2 functional ``past_kv`` / ``use_cache`` interface
        or the Phase 5 pre-allocated ``kv_cache`` (requires ``layer_idx``).
        """
        if kv_cache is not None:
            if past_kv is not None or use_cache:
                raise ValueError("Pass either kv_cache or past_kv/use_cache, not both.")
            if layer_idx is None:
                raise ValueError("layer_idx is required when kv_cache is provided.")

        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, T, d_model], got {tuple(x.shape)}.")
        batch_size, seq_len, d_model = x.shape
        if batch_size < 1:
            raise ValueError("Batch size B must be >= 1.")
        if seq_len < 1:
            raise ValueError(f"Sequence length T must be >= 1, got {seq_len}.")
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}.")

        if kv_cache is not None:
            assert layer_idx is not None
            past_len = kv_cache.layer_seq_len(layer_idx)
        elif past_kv is not None:
            past_len = self._validate_past_kv(past_kv, batch_size)
        else:
            past_len = 0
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

        # 3. Update pre-allocated KVCache (zero-concat path) or functional past_kv.
        if kv_cache is not None:
            assert layer_idx is not None
            k, v = kv_cache.update(layer_idx, k, v)
            if k.dtype != q.dtype:
                k = k.to(dtype=q.dtype)
                v = v.to(dtype=q.dtype)
        elif past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        # 4–7. Attention computation: manual explicit matmuls (default) or Phase 9 SDPA.
        if self.attn_backend == "sdpa":
            if return_attn_weights:
                raise ValueError("return_attn_weights=True is only supported with attn_backend='manual'.")
            dp = self.attn_dropout_p if self.training else 0.0
            if past_len == 0:
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=True)
            elif seq_len == 1:
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=False)
            else:
                mask_slice = self.causal_mask[past_len : past_len + seq_len, :total_kv_len]
                ctx = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask_slice.unsqueeze(0).unsqueeze(0),
                    dropout_p=dp,
                    is_causal=False,
                )
            attn_weights = None
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            mask_slice = self.causal_mask[past_len : past_len + seq_len, :total_kv_len]
            scores = scores.masked_fill(~mask_slice.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_weights = torch.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
            attn_dropped = self.attn_dropout(attn_weights)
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
