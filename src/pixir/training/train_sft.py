"""Stage 2 instruction fine-tuning (SFT) loop with assistant-only loss and early stopping."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pixir.model.transformer import PIXIRModel
from pixir.training.checkpoint import load_checkpoint, rotate_checkpoints, save_checkpoint
from pixir.training.optim import CosineWarmupScheduler, build_adamw_optimizer
from pixir.training.sft_dataset import IGNORE_INDEX
from pixir.training.train_pretrain import _cycle_loader, _resolve_amp
from pixir.utils.logging import get_logger
from pixir.utils.seed import set_seed

_VALID_AMP = {"none", "fp16", "bf16"}


@dataclass(frozen=True)
class SFTTrainConfig:
    """Hyperparameters for Stage 2 instruction fine-tuning (lower LR than Stage 1)."""

    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 1407
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 70
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    amp_dtype: str = "none"
    early_stopping_patience: int = 4
    min_delta: float = 1e-4
    ignore_index: int = IGNORE_INDEX
    log_every: int = 25
    eval_every: int = 100
    save_every: int = 200
    keep_last_checkpoints: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "grad_accum_steps",
            "max_steps",
            "early_stopping_patience",
            "log_every",
            "eval_every",
            "save_every",
            "keep_last_checkpoints",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}.")
        if isinstance(self.warmup_steps, bool) or not (0 <= self.warmup_steps <= self.max_steps):
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be in [0, {self.max_steps}]."
            )
        if self.lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.lr:
            raise ValueError(f"Invalid learning rates: lr={self.lr}, min_lr={self.min_lr}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}.")
        if self.min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}.")
        if self.amp_dtype not in _VALID_AMP:
            raise ValueError(
                f"amp_dtype must be one of {sorted(_VALID_AMP)}, got {self.amp_dtype!r}."
            )


class EarlyStopper:
    """Stop SFT cleanly when validation loss stops improving for ``patience`` evals."""

    def __init__(self, *, patience: int = 4, min_delta: float = 1e-4) -> None:
        if isinstance(patience, bool) or patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience!r}.")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta!r}.")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss = float("inf")
        self.bad_evals = 0
        self.should_stop = False

    def update(self, val_loss: float) -> tuple[bool, bool]:
        """Record a new validation loss and return ``(is_best, should_stop)``."""
        if not math.isfinite(val_loss):
            raise ValueError(f"val_loss must be finite, got {val_loss!r}.")
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.bad_evals = 0
            return True, False
        self.bad_evals += 1
        if self.bad_evals >= self.patience:
            self.should_stop = True
        return False, self.should_stop

    def state_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "bad_evals": self.bad_evals,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_loss = float(state.get("best_loss", float("inf")))
        self.bad_evals = int(state.get("bad_evals", 0))
        self.should_stop = bool(state.get("should_stop", False))


def sft_train_one_step(
    model: PIXIRModel,
    batch_iter: Iterator[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: CosineWarmupScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device,
    grad_accum_steps: int = 1,
    grad_clip: float = 1.0,
    autocast_dtype: torch.dtype | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, float]:
    """Execute one SFT optimizer step averaging strictly over unmasked assistant tokens."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    assistant_tokens = 0
    total_tokens = 0
    valid_microbatches = 0
    use_amp = autocast_dtype is not None and device.type == "cuda"

    for _ in range(grad_accum_steps):
        x, y = next(batch_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        active = int((y != ignore_index).sum().item())
        total_tokens += int(x.numel())
        if active == 0:
            continue

        if use_amp:
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                _, loss = model(x, targets=y, ignore_index=ignore_index)
        else:
            _, loss = model(x, targets=y, ignore_index=ignore_index)

        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"Encountered non-finite SFT loss: {loss!r}")

        scaled_loss = loss / float(grad_accum_steps)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        accum_loss += float(loss.detach().item())
        assistant_tokens += active
        valid_microbatches += 1

    if valid_microbatches == 0:
        raise RuntimeError("SFT step encountered zero unmasked assistant target tokens.")

    mean_loss = accum_loss / float(valid_microbatches)
    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Encountered non-finite SFT gradient norm: {grad_norm}")

    lr_used = (
        scheduler.get_last_lr()
        if scheduler is not None
        else float(optimizer.param_groups[0]["lr"])
    )
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    if scheduler is not None:
        scheduler.step()

    return {
        "loss": mean_loss,
        "grad_norm": grad_norm,
        "lr": lr_used,
        "assistant_tokens": float(assistant_tokens),
        "total_tokens": float(total_tokens),
    }


def run_sft(
    model: PIXIRModel,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    cfg: SFTTrainConfig,
    *,
    checkpoint_dir: str | Path,
    base_checkpoint: str | Path | None = None,
    resume_from: str | Path | None = None,
    device: str | torch.device = "cpu",
    eval_fn: Callable[[PIXIRModel, int], dict[str, float]] | None = None,
    log_file: str | Path | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Run Stage 2 SFT starting from ``v0.1-base`` weights (or resuming an SFT checkpoint)."""
    if base_checkpoint is not None and resume_from is not None:
        raise ValueError("Pass either base_checkpoint (fresh SFT) or resume_from (resume SFT), not both.")

    dev = torch.device(device)
    set_seed(cfg.seed)
    logger = get_logger("pixir.training.sft", log_file=log_file)
    model = model.to(dev)

    if base_checkpoint is not None:
        base_meta = load_checkpoint(
            base_checkpoint,
            model,
            optimizer=None,
            scheduler=None,
            device=dev,
            restore_rng=False,
        )
        logger.info(
            "Loaded base weights ONLY from %s (base step=%d, base val_loss=%.4f)",
            base_checkpoint,
            base_meta["global_step"],
            base_meta["best_val_loss"],
        )

    optimizer = build_adamw_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineWarmupScheduler(
        optimizer,
        max_lr=cfg.lr,
        min_lr=cfg.min_lr,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
    )
    autocast_dtype, use_scaler = _resolve_amp(cfg.amp_dtype, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None
    early_stopper = EarlyStopper(
        patience=cfg.early_stopping_patience,
        min_delta=cfg.min_delta,
    )

    start_step = 0
    best_val_loss = float("inf")
    assistant_tokens_seen = 0
    total_tokens_seen = 0
    early_stopped = False

    if resume_from is not None:
        restored = load_checkpoint(
            resume_from,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=dev,
            restore_rng=True,
        )
        start_step = restored["global_step"]
        best_val_loss = restored["best_val_loss"]
        extra = restored["extra"]
        assistant_tokens_seen = int(extra.get("assistant_tokens_seen", 0))
        total_tokens_seen = int(extra.get("total_tokens_seen", 0))
        if isinstance(extra.get("early_stopper"), dict):
            early_stopper.load_state_dict(extra["early_stopper"])
        else:
            early_stopper.best_loss = best_val_loss
        logger.info(
            "Resumed SFT from %s at step=%d best_val_loss=%.4f assistant_tokens=%d",
            resume_from,
            start_step,
            best_val_loss,
            assistant_tokens_seen,
        )

    end_step = (
        cfg.max_steps
        if stop_after_steps is None
        else min(cfg.max_steps, start_step + stop_after_steps)
    )
    batch_iter = _cycle_loader(train_loader)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    eval_history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    step_tok_window = 0.0

    for step in range(start_step, end_step):
        metrics = sft_train_one_step(
            model,
            batch_iter,
            optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=dev,
            grad_accum_steps=cfg.grad_accum_steps,
            grad_clip=cfg.grad_clip,
            autocast_dtype=autocast_dtype,
            ignore_index=cfg.ignore_index,
        )
        next_step = step + 1
        assistant_tokens_seen += int(metrics["assistant_tokens"])
        total_tokens_seen += int(metrics["total_tokens"])
        step_tok_window += metrics["total_tokens"]
        history.append({"step": float(next_step), **metrics})

        if next_step % cfg.log_every == 0 or next_step == end_step or next_step == start_step + 1:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            logger.info(
                "sft step=%d/%d loss=%.4f grad_norm=%.3f lr=%.2e tok/s=%.0f asst_toks=%d",
                next_step,
                cfg.max_steps,
                metrics["loss"],
                metrics["grad_norm"],
                metrics["lr"],
                step_tok_window / elapsed,
                assistant_tokens_seen,
            )
            t_start = time.perf_counter()
            step_tok_window = 0.0

        is_eval_step = eval_fn is not None and (
            next_step % cfg.eval_every == 0 or next_step == end_step
        )
        if is_eval_step and eval_fn is not None:
            eval_metrics = eval_fn(model, next_step)
            val_loss = float(eval_metrics["val_loss"])
            ppl = float(eval_metrics.get("perplexity", math.exp(min(val_loss, 20.0))))
            eval_history.append({"step": float(next_step), "val_loss": val_loss, "perplexity": ppl})
            is_best, should_stop = early_stopper.update(val_loss)
            logger.info(
                "sft eval step=%d val_loss=%.4f ppl=%.2f bad_evals=%d/%d",
                next_step,
                val_loss,
                ppl,
                early_stopper.bad_evals,
                early_stopper.patience,
            )
            if is_best:
                best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler=scheduler,
                    global_step=next_step,
                    best_val_loss=best_val_loss,
                    extra={
                        "stage": "stage2_sft",
                        "tokens_seen": total_tokens_seen,
                        "assistant_tokens_seen": assistant_tokens_seen,
                        "early_stopper": early_stopper.state_dict(),
                    },
                )
                logger.info("Saved new best SFT checkpoint (val_loss=%.4f) -> best.pt", best_val_loss)
            if should_stop:
                early_stopped = True
                logger.info(
                    "Early stopping triggered at step=%d (best_val_loss=%.4f).",
                    next_step,
                    best_val_loss,
                )

        if next_step % cfg.save_every == 0 or next_step == end_step or early_stopped:
            extra = {
                "stage": "stage2_sft",
                "tokens_seen": total_tokens_seen,
                "assistant_tokens_seen": assistant_tokens_seen,
                "early_stopped": early_stopped,
                "early_stopper": early_stopper.state_dict(),
            }
            save_checkpoint(
                ckpt_dir / f"step_{next_step:06d}.pt",
                model,
                optimizer,
                scheduler=scheduler,
                global_step=next_step,
                best_val_loss=best_val_loss,
                extra=extra,
            )
            save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                optimizer,
                scheduler=scheduler,
                global_step=next_step,
                best_val_loss=best_val_loss,
                extra=extra,
            )
            rotate_checkpoints(ckpt_dir, keep_last=cfg.keep_last_checkpoints)

        if early_stopped:
            end_step = next_step
            break

    return {
        "start_step": start_step,
        "end_step": end_step,
        "best_val_loss": best_val_loss,
        "assistant_tokens_seen": assistant_tokens_seen,
        "total_tokens_seen": total_tokens_seen,
        "early_stopped": early_stopped,
        "history": history,
        "eval_history": eval_history,
    }
