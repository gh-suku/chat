"""Memory-mapped packed causal LM dataset and reproducible DataLoader helper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pixir.training.packer import compute_num_windows
from pixir.utils.seed import seed_worker


class PackedTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Read fixed-length shifted ``(x, y)`` windows from a ``uint16`` token ``.bin`` file.

    Returns tensors of shape ``[seq_len]`` (``torch.long``) where ``y[t] == x[t + 1]``.
    Opens the ``np.memmap`` lazily inside workers so DataLoader multiprocessing
    remains pickle-safe across Windows and Linux.
    """

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int = 512,
        *,
        stride: int | None = None,
        vocab_size: int | None = None,
    ) -> None:
        if isinstance(seq_len, bool) or seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len!r}.")
        step = seq_len if stride is None else stride
        if isinstance(step, bool) or step < 1:
            raise ValueError(f"stride must be >= 1, got {step!r}.")

        path = Path(bin_path)
        if not path.is_file():
            raise FileNotFoundError(f"Packed token file not found: {path}")
        size_bytes = path.stat().st_size
        if size_bytes % 2 != 0:
            raise ValueError(
                f"Packed uint16 file size ({size_bytes} bytes) is not a multiple of 2: {path}"
            )
        total_tokens = size_bytes // 2
        num_windows = compute_num_windows(total_tokens, seq_len, stride=step)
        if num_windows == 0:
            raise ValueError(
                f"File {path} has only {total_tokens} tokens; need at least {seq_len + 1} "
                f"for seq_len={seq_len}."
            )

        self.bin_path = path
        self.seq_len = seq_len
        self.stride = step
        self.vocab_size = vocab_size
        self.total_tokens = total_tokens
        self._num_windows = num_windows
        self._memmap: np.memmap | None = None

    def _get_memmap(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._memmap

    def __len__(self) -> int:
        return self._num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"Index must be an int, got {type(idx).__name__}.")
        if idx < 0:
            idx += self._num_windows
        if not (0 <= idx < self._num_windows):
            raise IndexError(f"Index {idx} out of range [0, {self._num_windows - 1}].")

        mm = self._get_memmap()
        start = idx * self.stride
        end = start + self.seq_len + 1
        chunk = np.array(mm[start:end], dtype=np.int64, copy=True)

        if self.vocab_size is not None and int(chunk.max()) >= self.vocab_size:
            raise ValueError(
                f"Token ID {int(chunk.max())} in {self.bin_path} exceeds vocab_size={self.vocab_size}."
            )

        tensor = torch.from_numpy(chunk)
        x = tensor[:-1].contiguous()
        y = tensor[1:].contiguous()
        return x, y

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        # Drop live memmap handle before pickling across DataLoader workers.
        state["_memmap"] = None
        return state


def create_dataloader(
    dataset: PackedTokenDataset,
    *,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = False,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Build a reproducible, worker-safe PyTorch DataLoader for packed token windows."""
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}.")
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed!r}.")

    generator = torch.Generator()
    generator.manual_seed(seed)
    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=seed_worker,
    )
