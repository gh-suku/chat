"""Experimental symmetric per-position INT8 KV-cache (Phase 9 · Day 43).

Isolated from the default ``KVCache`` FP32/FP16 path.
Memory breakdown for ``PIXIR-4180K`` (``B=1, L=6, H=6, max_seq_len=512, D=32``):
    - Raw INT8 K+V elements: ``2 * 6 * 1 * 6 * 512 * 32 * 1 = 1,179,648`` B (``1.125 MiB``)
    - FP32 per-position/head scales: ``2 * 6 * 1 * 6 * 512 * 1 * 4 = 147,456`` B (``0.141 MiB``)
    - Total honest footprint: ``1,327,104`` B (``1.266 MiB``, **3.56× smaller than FP32**!)
"""

from __future__ import annotations

import torch

from pixir.model.config import PIXIRConfig


def _quantize_symmetric_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector INT8 quantization along last dim ``D``."""
    xf = x.detach().float()
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(xf / scales), min=-127.0, max=127.0).to(torch.int8)
    return q, scales


def _dequantize_symmetric_int8(q: torch.Tensor, scales: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scales).to(dtype=dtype)


class Int8KVCache:
    """Experimental quantized KV cache compatible with ``PIXIRModel(..., kv_cache=...)``."""

    def __init__(
        self,
        *,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        d_head: int,
        compute_dtype: torch.dtype = torch.float32,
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
        self.compute_dtype = compute_dtype
        self.device = torch.device(device)

        q_shape = (batch_size, n_heads, max_seq_len, d_head)
        s_shape = (batch_size, n_heads, max_seq_len, 1)
        self._kq = [torch.zeros(q_shape, dtype=torch.int8, device=self.device) for _ in range(n_layers)]
        self._vq = [torch.zeros(q_shape, dtype=torch.int8, device=self.device) for _ in range(n_layers)]
        self._ks = [torch.ones(s_shape, dtype=torch.float32, device=self.device) for _ in range(n_layers)]
        self._vs = [torch.ones(s_shape, dtype=torch.float32, device=self.device) for _ in range(n_layers)]
        self._layer_lens = [0] * n_layers

    @classmethod
    def from_config(
        cls,
        config: PIXIRConfig,
        *,
        batch_size: int = 1,
        compute_dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> Int8KVCache:
        return cls(
            n_layers=config.n_layers,
            batch_size=batch_size,
            n_heads=config.n_heads,
            max_seq_len=config.max_seq_len,
            d_head=config.d_head,
            compute_dtype=compute_dtype,
            device=device,
        )

    def layer_seq_len(self, layer_idx: int) -> int:
        return self._layer_lens[layer_idx]

    @property
    def seq_len(self) -> int:
        if len(set(self._layer_lens)) != 1:
            raise RuntimeError(f"Int8KVCache layer lengths out of sync: {self._layer_lens}.")
        return self._layer_lens[0]

    @property
    def remaining(self) -> int:
        return self.max_seq_len - self.seq_len

    def data_byte_size(self) -> int:
        """Bytes of quantized INT8 K+V elements alone (excludes FP32 scales)."""
        return sum(t.numel() * t.element_size() for t in (*self._kq, *self._vq))

    def byte_size(self) -> int:
        """Honest total bytes including both INT8 values and FP32 scale tensors."""
        return self.data_byte_size() + sum(t.numel() * t.element_size() for t in (*self._ks, *self._vs))

    def update(
        self,
        layer_idx: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self._layer_lens[layer_idx]
        t_new = int(new_k.shape[2])
        end = start + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"Int8KVCache overflow on layer {layer_idx}: {start} + {t_new} > {self.max_seq_len}."
            )
        kq, ks = _quantize_symmetric_int8(new_k)
        vq, vs = _quantize_symmetric_int8(new_v)
        self._kq[layer_idx][:, :, start:end, :].copy_(kq.to(self.device))
        self._ks[layer_idx][:, :, start:end, :].copy_(ks.to(self.device))
        self._vq[layer_idx][:, :, start:end, :].copy_(vq.to(self.device))
        self._vs[layer_idx][:, :, start:end, :].copy_(vs.to(self.device))
        self._layer_lens[layer_idx] = end
        return self.get(layer_idx)

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = self._layer_lens[layer_idx]
        k = _dequantize_symmetric_int8(
            self._kq[layer_idx][:, :, :end, :],
            self._ks[layer_idx][:, :, :end, :],
            dtype=self.compute_dtype,
        )
        v = _dequantize_symmetric_int8(
            self._vq[layer_idx][:, :, :end, :],
            self._vs[layer_idx][:, :, :end, :],
            dtype=self.compute_dtype,
        )
        return k, v

    def reset(self) -> None:
        self._layer_lens = [0] * self.n_layers
