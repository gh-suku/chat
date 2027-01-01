"""Token embedding table and tied LM-head projection helper for PIXIR-4180K."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixir.model.config import PIXIRConfig


class TokenEmbedding(nn.Module):
    """Token embedding lookup ``[B, T] -> [B, T, d_model]``.

    Positional information is NOT added here — ``PIXIR-4180K`` uses Rotary
    Positional Embeddings (RoPE) on ``Q`` and ``K`` inside self-attention.

    The output LM head can tie directly to ``self.weight`` via
    ``project_tied(hidden)``, which computes ``F.linear(hidden, self.weight)``
    with zero additional trainable parameters (saving ``V * d_model = 1,572,864``
    parameters at ``V=8192, d_model=192``).
    """

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.d_model = config.d_model
        self.max_seq_len = config.max_seq_len
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)

    @property
    def weight(self) -> nn.Parameter:
        """Shared embedding matrix of shape ``[vocab_size, d_model]``."""
        return self.embedding.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings for integer token IDs ``[B, T]``.

        Validates shape, dtype, and context bounds without GPU host-device sync.
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"token_ids must be 2D [B, T], got shape {tuple(token_ids.shape)}."
            )
        if token_ids.dtype != torch.long:
            raise ValueError(
                f"token_ids must have dtype torch.long, got {token_ids.dtype}."
            )
        batch_size, seq_len = token_ids.shape
        if batch_size < 1:
            raise ValueError("Batch size B must be >= 1.")
        if seq_len < 1 or seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length T={seq_len} out of valid range [1, {self.max_seq_len}]."
            )
        return self.embedding(token_ids)

    def project_tied(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project final hidden states ``[B, T, d_model] -> [B, T, vocab_size]`` using tied weights."""
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model:
            raise ValueError(
                f"hidden must have shape [B, T, {self.d_model}], got {tuple(hidden.shape)}."
            )
        return F.linear(hidden, self.weight)
