"""Pre-LayerNorm Transformer Decoder Block for PIXIR-4180K."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from pixir.model.attention import CausalSelfAttention, PastKV
from pixir.model.config import PIXIRConfig
from pixir.model.ffn import FeedForward

if TYPE_CHECKING:
    from pixir.inference.kv_cache import KVCache


class DecoderBlock(nn.Module):
    """Pre-LayerNorm decoder block with residual highways.

    Dataflow:
        1. ``x = x + attn(ln1(x), past_kv=past_kv, use_cache=use_cache)``
        2. ``x = x + ffn(ln2(x))``
    """

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.ln1 = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
            bias=config.ln_bias,
        )
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
            bias=config.ln_bias,
        )
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: PastKV | None = None,
        use_cache: bool = False,
        kv_cache: KVCache | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKV]:
        """Transform hidden states ``[B, T, d_model]`` through attention and FFN residuals."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x of shape [B, T, {self.d_model}], got {tuple(x.shape)}."
            )

        norm1 = self.ln1(x)
        if use_cache:
            attn_out, present_kv = self.attn(
                norm1, past_kv=past_kv, use_cache=True, kv_cache=kv_cache, layer_idx=layer_idx
            )
            x = x + attn_out
            x = x + self.ffn(self.ln2(x))
            return x, present_kv

        attn_out = self.attn(
            norm1, past_kv=past_kv, use_cache=False, kv_cache=kv_cache, layer_idx=layer_idx
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x
