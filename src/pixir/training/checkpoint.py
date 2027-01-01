"""Atomic training checkpoint save/load with full RNG restoration (Google Drive safe)."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixir.model.transformer import PIXIRModel
from pixir.training.optim import CosineWarmupScheduler

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def capture_rng_state() -> dict[str, Any]:
    """Snapshot Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states from snapshot."""
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    torch_cpu = rng_state.get("torch_cpu")
    if torch_cpu is not None:
        cpu_tensor = torch_cpu.detach().cpu().to(dtype=torch.uint8)
        torch.set_rng_state(cpu_tensor)
    torch_cuda = rng_state.get("torch_cuda")
    if torch_cuda is not None and torch.cuda.is_available():
        cuda_states = [s.detach().cpu().to(dtype=torch.uint8) for s in torch_cuda]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    ckpt_path: str | Path,
    model: PIXIRModel,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: CosineWarmupScheduler | None = None,
    global_step: int,
    best_val_loss: float = float("inf"),
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a resumable training checkpoint via ``.tmp`` + ``replace``."""
    dest = Path(ckpt_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "rng_state": capture_rng_state(),
        "extra": dict(extra) if extra is not None else {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(dest)
    return dest


def load_checkpoint(
    ckpt_path: str | Path,
    model: PIXIRModel,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: CosineWarmupScheduler | None = None,
    device: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load a trusted local/Drive checkpoint and restore model, optim, scheduler, and RNG.

    Note:
        Uses ``weights_only=False`` because Python/NumPy RNG states and metadata
        are serialized alongside tensors. Load only checkpoints produced by your
        own PIXIR training runs.
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload = torch.load(path, map_location=device, weights_only=False)
    saved_cfg = payload.get("model_config")
    if saved_cfg is not None and saved_cfg != model.config.to_dict():
        raise ValueError(
            f"Checkpoint model_config mismatch at {path}: "
            f"saved={saved_cfg}, current={model.config.to_dict()}."
        )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    if model.config.tie_embeddings:
        # Ensure exact shared storage pointer after load_state_dict.
        model.lm_head.weight = model.tok_emb.weight

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if restore_rng and payload.get("rng_state") is not None:
        restore_rng_state(payload["rng_state"])

    return {
        "global_step": int(payload["global_step"]),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "extra": dict(payload.get("extra", {})),
        "model_config": saved_cfg,
    }


def rotate_checkpoints(ckpt_dir: str | Path, *, keep_last: int = 3) -> list[Path]:
    """Keep only the newest ``keep_last`` ``step_*.pt`` checkpoints; never delete ``best.pt``/``latest.pt``."""
    if isinstance(keep_last, bool) or keep_last < 1:
        raise ValueError(f"keep_last must be >= 1, got {keep_last!r}.")
    directory = Path(ckpt_dir)
    if not directory.is_dir():
        return []

    step_files: list[tuple[int, Path]] = []
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        match = _STEP_CKPT_RE.match(entry.name)
        if match:
            step_files.append((int(match.group(1)), entry))

    step_files.sort(key=lambda pair: pair[0])
    removed: list[Path] = []
    if len(step_files) > keep_last:
        for _, old_path in step_files[:-keep_last]:
            old_path.unlink(missing_ok=True)
            removed.append(old_path)
    return removed
