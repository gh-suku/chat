"""Deterministic seeding helpers for Python, NumPy, PyTorch, and CUDA."""

from __future__ import annotations

import os
import random

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    torch = None  # type: ignore[assignment]

MAX_SEED = 2**32 - 1


def _validate_seed(seed: int) -> int:
    # bool is a subclass of int in Python; reject booleans explicitly.
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be an int, got {type(seed).__name__}.")
    if not (0 <= seed <= MAX_SEED):
        raise ValueError(f"Seed must be in [0, {MAX_SEED}], got {seed}.")
    return seed


def set_seed(seed: int, deterministic: bool = True) -> int:
    """Seed Python, NumPy, PyTorch CPU, and CUDA RNGs deterministically.

    Args:
        seed: Integer seed in ``[0, 2**32 - 1]``.
        deterministic: When True and PyTorch is available, disables cuDNN
            benchmarking and enables deterministic algorithms (``warn_only=True``
            so unsupported rare ops warn instead of crashing).

    Returns:
        The validated seed value.

    Note:
        Setting ``PYTHONHASHSEED`` only affects newly spawned child processes.
        For strict cuBLAS determinism on CUDA, also set
        ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` before importing/initializing CUDA.
    """
    validated = _validate_seed(seed)

    os.environ["PYTHONHASHSEED"] = str(validated)
    random.seed(validated)

    if np is not None:
        np.random.seed(validated)

    if torch is not None:
        torch.manual_seed(validated)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(validated)
        if deterministic:
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            if hasattr(torch, "use_deterministic_algorithms"):
                torch.use_deterministic_algorithms(True, warn_only=True)

    return validated


def seed_worker(worker_id: int) -> None:
    """PyTorch DataLoader ``worker_init_fn`` for reproducible worker RNG streams."""
    del worker_id  # Worker uniqueness is already embedded in torch.initial_seed().
    if torch is None:
        return
    worker_seed = int(torch.initial_seed()) % (MAX_SEED + 1)
    random.seed(worker_seed)
    if np is not None:
        np.random.seed(worker_seed)
