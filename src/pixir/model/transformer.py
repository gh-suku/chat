"""Full PIXIR-4180K Decoder-Only Transformer with tied embeddings and GPT init."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixir.model.attention import PastKV
from pixir.model.block import DecoderBlock
from pixir.model.config import PIXIRConfig
from pixir.model.embeddings import TokenEmbedding


class PIXIRModel(nn.Module):
    """From-scratch Decoder-Only Transformer (``PIXIR-4180K``).

    Architecture (locked via ADR-007):
        - ``TokenEmbedding``: ``[B, T] -> [B, T, 192]`` (no additive pos emb)
        - ``6 × DecoderBlock``: Pre-LN + manual causal MHA (RoPE on Q/K) + GELU FFN (`d_ff=744`)
        - Final ``LayerNorm``: ``ln_f``
        - Tied LM Head: ``lm_head.weight`` shares exact storage with ``tok_emb.weight``
          (``F.linear(x, tok_emb.weight)`` with ``0`` extra trainable params)
    """

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = TokenEmbedding(config)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
            bias=config.ln_bias,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply GPT-style normal init with scaled residual output projections."""
        for name, module in self.named_modules():
            # Skip re-initializing lm_head when tied so shared storage is initialized once.
            if self.config.tie_embeddings and name == "lm_head":
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Scale residual output projections by 1 / sqrt(2 * n_layers) to stabilize deep stacks.
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        past_kvs: Sequence[PastKV | None] | None = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[PastKV]]
    ):
        """Forward pass returning ``(logits, loss)`` or ``(logits, loss, present_kvs)``.

        Args:
            token_ids: Integer token IDs of shape ``[B, T]`` (``torch.long``).
            targets: Optional next-token target IDs of shape ``[B, T]`` (``torch.long``).
            past_kvs: Optional per-layer cached ``(k, v)`` tuples of length ``n_layers``.
            use_cache: Return updated per-layer ``(k, v)`` tuples when True.
            ignore_index: Target index ignored by cross-entropy loss (default ``-100``).
        """
        if past_kvs is not None and len(past_kvs) != self.config.n_layers:
            raise ValueError(
                f"past_kvs must have length n_layers={self.config.n_layers}, got {len(past_kvs)}."
            )

        x = self.drop(self.tok_emb(token_ids))
        present_kvs: list[PastKV] = []

        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_kvs[layer_idx] if past_kvs is not None else None
            if use_cache:
                x, present_kv = block(x, past_kv=layer_past, use_cache=True)
                present_kvs.append(present_kv)
            else:
                x = block(x, past_kv=layer_past, use_cache=False)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"token_ids shape {tuple(token_ids.shape)}."
                )
            if targets.dtype != torch.long:
                raise ValueError(f"targets must have dtype torch.long, got {targets.dtype}.")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss
