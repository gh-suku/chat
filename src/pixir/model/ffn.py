"""Position-wise GELU Feed-Forward Network for PIXIR-4180K."""

from __future__ import annotations

import torch
import torch.nn as nn

from pixir.model.config import PIXIRConfig


class FeedForward(nn.Module):
    """Two-layer MLP sublayer: ``Linear(d_model, d_ff) -> GELU -> Linear(d_ff, d_model) -> Dropout``."""

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)
        self.act = nn.GELU(approximate="none")
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply position-wise FFN to hidden states ``[B, T, d_model]``."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x of shape [B, T, {self.d_model}], got {tuple(x.shape)}."
            )
        return self.dropout(self.fc2(self.act(self.fc1(x))))
