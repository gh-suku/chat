"""Stage 1 causal language-modeling pretraining loop for PIXIR-4180K."""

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
from pixir.utils.logging import get_logger
from pixir.utils.seed import set_seed

_VALID_AMP = {"none", "fp16", "bf16"}


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters controlling Stage 1 pretraining loop execution."""

    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 4575
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    amp_dtype: str = "none"
    log_every: int = 25
    eval_every: int = 250
    save_every: int = 250
    keep_last_checkpoints: int = 3
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("batch_size", "grad_accum_steps", "max_steps", "log_every", "eval_every", "save_every", "keep_last_checkpoints"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}.")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError(f"warmup_steps ({self.warmup_steps}) must be in [0, {self.max_steps}].")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}.")
        if self.amp_dtype not in _VALID_AMP:
            raise ValueError(f"amp_dtype must be one of {sorted(_VALID_AMP)}, got {self.amp_dtype!r}.")


def _cycle_loader(loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def _resolve_amp(amp_dtype: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    if amp_dtype == "none" or device.type != "cuda":
        return None, False
    if amp_dtype == "fp16":
        return torch.float16, True
    return torch.bfloat16, False


def train_one_step(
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
) -> dict[str, float]:
    """Execute one optimizer step with optional gradient accumulation, AMP, and clipping."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    tokens_in_step = 0
    use_amp = autocast_dtype is not None and device.type == "cuda"

    for _ in range(grad_accum_steps):
        x, y = next(batch_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        tokens_in_step += int(x.numel())

        if use_amp:
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                _, loss = model(x, targets=y)
        else:
            _, loss = model(x, targets=y)

        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"Encountered non-finite loss: {loss!r}")

        scaled_loss = loss / float(grad_accum_steps)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        accum_loss += float(loss.detach().item()) / float(grad_accum_steps)

    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Encountered non-finite gradient norm: {grad_norm}")

    lr_used = scheduler.get_last_lr() if scheduler is not None else float(optimizer.param_groups[0]["lr"])
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    if scheduler is not None:
        scheduler.step()

    return {
        "loss": accum_loss,
        "grad_norm": grad_norm,
        "lr": lr_used,
        "tokens": float(tokens_in_step),
    }


def run_pretrain(
    model: PIXIRModel,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    cfg: TrainConfig,
    *,
    checkpoint_dir: str | Path,
    device: str | torch.device = "cpu",
    resume_from: str | Path | None = None,
    eval_fn: Callable[[PIXIRModel, int], dict[str, float]] | None = None,
    log_file: str | Path | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 pretraining loop with atomic Drive checkpointing and resume support."""
    dev = torch.device(device)
    set_seed(cfg.seed)
    logger = get_logger("pixir.training.pretrain", log_file=log_file)
    model = model.to(dev)

    optimizer = build_adamw_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineWarmupScheduler(
        optimizer,
        max_lr=cfg.lr,
        min_lr=cfg.min_lr,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
    )
    autocast_dtype, use_scaler = _resolve_amp(cfg.amp_dtype, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    start_step = 0
    best_val_loss = float("inf")
    tokens_seen = 0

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
        tokens_seen = int(restored["extra"].get("tokens_seen", 0))
        logger.info(
            "Resumed from %s at global_step=%d best_val_loss=%.4f tokens_seen=%d",
            resume_from,
            start_step,
            best_val_loss,
            tokens_seen,
        )

    end_step = cfg.max_steps if stop_after_steps is None else min(cfg.max_steps, start_step + stop_after_steps)
    batch_iter = _cycle_loader(train_loader)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    step_tokens_window = 0.0

    for step in range(start_step, end_step):
        metrics = train_one_step(
            model,
            batch_iter,
            optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=dev,
            grad_accum_steps=cfg.grad_accum_steps,
            grad_clip=cfg.grad_clip,
            autocast_dtype=autocast_dtype,
        )
        next_step = step + 1
        tokens_seen += int(metrics["tokens"])
        step_tokens_window += metrics["tokens"]
        record = {"step": float(next_step), **metrics}
        history.append(record)

        if next_step % cfg.log_every == 0 or next_step == end_step or next_step == start_step + 1:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_per_s = step_tokens_window / elapsed
            logger.info(
                "step=%d/%d loss=%.4f grad_norm=%.3f lr=%.2e tok/s=%.0f tokens_seen=%d",
                next_step,
                cfg.max_steps,
                metrics["loss"],
                metrics["grad_norm"],
                metrics["lr"],
                tok_per_s,
                tokens_seen,
            )
            t_start = time.perf_counter()
            step_tokens_window = 0.0

        is_eval_step = eval_fn is not None and (next_step % cfg.eval_every == 0 or next_step == end_step)
        if is_eval_step and eval_fn is not None:
            eval_metrics = eval_fn(model, next_step)
            val_loss = float(eval_metrics["val_loss"])
            ppl = float(eval_metrics.get("perplexity", math.exp(min(val_loss, 20.0))))
            logger.info("eval step=%d val_loss=%.4f perplexity=%.2f", next_step, val_loss, ppl)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler=scheduler,
                    global_step=next_step,
                    best_val_loss=best_val_loss,
                    extra={"tokens_seen": tokens_seen},
                )
                logger.info("Saved new best checkpoint (val_loss=%.4f) -> best.pt", best_val_loss)

        if next_step % cfg.save_every == 0 or next_step == end_step:
            extra = {"tokens_seen": tokens_seen}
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

    return {
        "start_step": start_step,
        "end_step": end_step,
        "best_val_loss": best_val_loss,
        "tokens_seen": tokens_seen,
        "history": history,
    }
