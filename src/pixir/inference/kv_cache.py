"""Pre-allocated per-layer Key/Value cache for autoregressive PIXIR inference.

Memory budget per token across all layers:
    ``Bytes/token = 2 (K & V) * n_layers * batch_size * n_heads * d_head * sizeof(dtype)``

For ``PIXIR-4180K`` (``B=1, L=6, H=6, D=32, max_seq_len=512``):
    - ``FP32``: ``4,718,592`` bytes (``4.50 MiB``)
    - ``FP16`` / ``BF16``: ``2,359,296`` bytes (``2.25 MiB``)

Conceptual reminder (ARCHITECTURE.md §5.2):
    KV caching avoids redundant K/V compute during decoding; it does NOT extend
    the ``512``-token context window.
"""

from __future__ import annotations

import torch

from pixir.model.config import PIXIRConfig


class KVCache:
    """Pre-allocated zero-concatenation KV-cache storing ``[B, n_heads, max_seq_len, d_head]`` per layer."""

    def __init__(
        self,
        *,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        d_head: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        for name, val in (
            ("n_layers", n_layers),
            ("batch_size", batch_size),
            ("n_heads", n_heads),
            ("max_seq_len", max_seq_len),
            ("d_head", d_head),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}.")

        self.n_layers = n_layers
        self.batch_size = batch_size
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.d_head = d_head
        self.dtype = dtype
        self.device = torch.device(device)

        buf_shape = (batch_size, n_heads, max_seq_len, d_head)
        self._k: list[torch.Tensor] = [
            torch.zeros(buf_shape, dtype=dtype, device=self.device)
            for _ in range(n_layers)
        ]
        self._v: list[torch.Tensor] = [
            torch.zeros(buf_shape, dtype=dtype, device=self.device)
            for _ in range(n_layers)
        ]
        self._layer_lens: list[int] = [0] * n_layers

    @classmethod
    def from_config(
        cls,
        config: PIXIRConfig,
        *,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> KVCache:
        """Allocate a ``KVCache`` matching a ``PIXIRConfig``."""
        return cls(
            n_layers=config.n_layers,
            batch_size=batch_size,
            n_heads=config.n_heads,
            max_seq_len=config.max_seq_len,
            d_head=config.d_head,
            dtype=dtype,
            device=device,
        )

    def _check_layer(self, layer_idx: int) -> None:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx {layer_idx!r} out of range [0, {self.n_layers - 1}].")

    def layer_seq_len(self, layer_idx: int) -> int:
        """Return number of cached tokens currently stored for ``layer_idx``."""
        self._check_layer(layer_idx)
        return self._layer_lens[layer_idx]

    @property
    def seq_len(self) -> int:
        """Committed sequence length across all layers (raises if layers are out of sync)."""
        if len(set(self._layer_lens)) != 1:
            raise RuntimeError(f"KVCache layer lengths out of sync: {self._layer_lens}.")
        return self._layer_lens[0]

    @property
    def remaining(self) -> int:
        """Number of token positions remaining before hitting ``max_seq_len``."""
        return self.max_seq_len - self.seq_len

    def byte_size(self) -> int:
        """Exact total bytes held by all pre-allocated K and V tensors."""
        return sum(t.numel() * t.element_size() for t in self._k) + sum(
            t.numel() * t.element_size() for t in self._v
        )

    def expected_byte_size(self) -> int:
        """Closed-form buffer size: ``2 * L * B * H * max_seq_len * D * itemsize``."""
        itemsize = self._k[0].element_size()
        return 2 * self.n_layers * self.batch_size * self.n_heads * self.max_seq_len * self.d_head * itemsize

    def update(
        self,
        layer_idx: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``new_k``/``new_v`` (``[B, n_heads, T, d_head]``) and return full views ``[B, n_heads, past+T, d_head]``."""
        self._check_layer(layer_idx)
        expected_prefix = (self.batch_size, self.n_heads)
        if new_k.ndim != 4 or new_v.ndim != 4 or new_k.shape != new_v.shape:
            raise ValueError(
                f"new_k and new_v must share 4D shape [B, n_heads, T, d_head], "
                f"got {tuple(new_k.shape)} and {tuple(new_v.shape)}."
            )
        if new_k.shape[0:2] != expected_prefix or new_k.shape[3] != self.d_head:
            raise ValueError(
                f"Expected [{self.batch_size}, {self.n_heads}, T, {self.d_head}], "
                f"got {tuple(new_k.shape)}."
            )
        new_tokens = int(new_k.shape[2])
        if new_tokens < 1:
            raise ValueError(f"Must append at least 1 token, got T={new_tokens}.")

        start = self._layer_lens[layer_idx]
        end = start + new_tokens
        if end > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow on layer {layer_idx}: past_len={start} + T={new_tokens} "
                f"exceeds max_seq_len={self.max_seq_len}. Reset or evict before appending."
            )

        self._k[layer_idx][:, :, start:end, :].copy_(new_k.to(device=self.device, dtype=self.dtype))
        self._v[layer_idx][:, :, start:end, :].copy_(new_v.to(device=self.device, dtype=self.dtype))
        self._layer_lens[layer_idx] = end

        return self._k[layer_idx][:, :, :end, :], self._v[layer_idx][:, :, :end, :]

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return read views ``[B, n_heads, cur_len, d_head]`` for ``layer_idx``."""
        self._check_layer(layer_idx)
        end = self._layer_lens[layer_idx]
        return self._k[layer_idx][:, :, :end, :], self._v[layer_idx][:, :, :end, :]

    def reset(self, *, zero_memory: bool = False) -> None:
        """Reset all layer cursors to ``0`` (optionally zeroing underlying memory)."""
        for idx in range(self.n_layers):
            self._layer_lens[idx] = 0
            if zero_memory:
                self._k[idx].zero_()
                self._v[idx].zero_()

    def evict_front(self, drop_count: int) -> int:
        """Evict the oldest ``drop_count`` cached tokens from every layer, returning new ``seq_len``.

        Important RoPE caveat:
            For RoPE models like ``PIXIR-4180K``, shifting cached keys directly
            leaves absolute rotary angles intact relative to earlier positions.
            Prefer ``generator.py``'s ``overflow_policy="sliding_window"``, which
            resets and re-prefills the trailing token IDs with clean RoPE positions
            ``0 .. keep - 1``. This low-level helper keeps cache capacity bounded
            when testing or using non-RoPE layouts.
        """
        cur = self.seq_len
        if isinstance(drop_count, bool) or not isinstance(drop_count, int) or not (1 <= drop_count <= cur):
            raise ValueError(f"drop_count must be in [1, {cur}], got {drop_count!r}.")
        keep = cur - drop_count
        if keep == 0:
            self.reset()
            return 0
        for idx in range(self.n_layers):
            # Clone before writing to prevent overlapping-slice aliasing issues.
            self._k[idx][:, :, :keep, :].copy_(self._k[idx][:, :, drop_count:cur, :].clone())
            self._v[idx][:, :, :keep, :].copy_(self._v[idx][:, :, drop_count:cur, :].clone())
            self._layer_lens[idx] = keep
        return keep
