"""Overfit-1-batch learning sanity check for PIXIR-4180K (Phase 2 · Day 10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.utils.seed import set_seed


def run_overfit(
    config: PIXIRConfig,
    *,
    steps: int = 80,
    lr: float = 3e-3,
    batch_size: int = 2,
    seq_len: int = 16,
    seed: int = 42,
    log_every: int = 10,
) -> dict[str, float]:
    """Train on a single synthetic batch to confirm gradients & optimization drive loss down."""
    set_seed(seed)
    model = PIXIRModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    seq = torch.randint(0, config.vocab_size, (batch_size, seq_len + 1), dtype=torch.long)
    x = seq[:, :-1]
    y = seq[:, 1:]

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None and torch.isfinite(loss), f"Non-finite loss at step {step}."
        loss_val = float(loss.item())
        if step == 0:
            initial_loss = loss_val
        final_loss = loss_val
        if step % log_every == 0 or step == steps:
            print(f"step={step:3d} | loss={loss_val:.4f}")
        if step < steps:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    return {"initial_loss": initial_loss, "final_loss": final_loss}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Overfit 1 tiny batch to verify PIXIRModel learns.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args(argv)

    cfg = PIXIRConfig.from_yaml(args.config)
    stats = run_overfit(cfg, steps=args.steps, lr=args.lr)
    print(f"Summary: initial={stats['initial_loss']:.4f} -> final={stats['final_loss']:.4f}")
    return 0 if stats["final_loss"] < 0.2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
