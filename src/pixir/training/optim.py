"""AdamW parameter grouping and cosine LR schedule with linear warmup."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def build_adamw_optimizer(
    model: nn.Module,
    *,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay applied only to ``ndim >= 2`` trainable tensors.

    Biases and 1D LayerNorm scale weights receive ``weight_decay = 0.0``.
    Deduplicates tied parameters via ``remove_duplicate=True``.
    """
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}.")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for _, param in model.named_parameters(remove_duplicate=True):
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def get_cosine_lr(
    step: int,
    *,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Compute learning rate at 0-indexed optimizer ``step`` using linear warmup + cosine decay.

    - For ``0 <= step < warmup_steps``: linear ramp ``max_lr * (step + 1) / warmup_steps``
      (hits ``max_lr`` at ``step == warmup_steps - 1``).
    - For ``warmup_steps <= step <= max_steps``: cosine decay from ``max_lr`` to ``min_lr``.
    - For ``step > max_steps``: constant ``min_lr``.
    """
    if isinstance(step, bool) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step!r}.")
    if max_lr <= 0.0:
        raise ValueError(f"max_lr must be > 0, got {max_lr}.")
    if min_lr < 0.0 or min_lr > max_lr:
        raise ValueError(f"min_lr ({min_lr}) must be in [0, max_lr ({max_lr})].")
    if isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps!r}.")
    if isinstance(warmup_steps, bool) or not (0 <= warmup_steps <= max_steps):
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be in [0, max_steps ({max_steps})]."
        )

    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


class CosineWarmupScheduler:
    """Minimal, checkpoint-safe linear warmup + cosine LR scheduler."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ) -> None:
        self.optimizer = optimizer
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.current_step = 0
        # Validate immediately and set step-0 LR.
        self._last_lr = self._apply_lr(0)

    def _apply_lr(self, step: int) -> float:
        lr = get_cosine_lr(
            step,
            max_lr=self.max_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            max_steps=self.max_steps,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def get_last_lr(self) -> float:
        return self._last_lr

    def step(self) -> float:
        """Advance scheduler by 1 optimizer step and update optimizer param groups."""
        self.current_step += 1
        self._last_lr = self._apply_lr(self.current_step)
        return self._last_lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_step": self.current_step,
            "last_lr": self._last_lr,
            "max_lr": self.max_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "max_steps": self.max_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.current_step = int(state["current_step"])
        self.max_lr = float(state["max_lr"])
        self.min_lr = float(state["min_lr"])
        self.warmup_steps = int(state["warmup_steps"])
        self.max_steps = int(state["max_steps"])
        self._last_lr = self._apply_lr(self.current_step)
