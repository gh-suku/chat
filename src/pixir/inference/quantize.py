"""Experimental from-scratch weight-only INT8 Linear quantization (Phase 9 · Day 44).

Replaces decoder-block ``nn.Linear`` layers (``w_q, w_k, w_v, w_o, fc1, fc2``) with
symmetric per-output-channel INT8 weights + FP32 scales while leaving tied
``tok_emb`` / ``lm_head`` untouched to preserve embedding weight tying cleanly.
Avoids deprecated ``torch.ao.quantization`` warnings on Python 3.14 / PyTorch 2.16.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixir.model.transformer import PIXIRModel


class Int8WeightOnlyLinear(nn.Module):
    """Per-output-channel symmetric INT8 weight storage with on-the-fly FP32 dequant."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        with torch.no_grad():
            wf = linear.weight.detach().float()
            max_abs = wf.abs().amax(dim=1, keepdim=True)
            scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
            w_int8 = torch.clamp(torch.round(wf / scales), min=-127.0, max=127.0).to(torch.int8)
        self.register_buffer("weight_int8", w_int8.contiguous())
        self.register_buffer("weight_scales", scales.contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.weight_int8.float() * self.weight_scales).to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_linear_layers_int8(model: PIXIRModel) -> PIXIRModel:
    """Return a quantized copy of ``model`` with decoder-block Linears stored in INT8."""
    q_model = copy.deepcopy(model).eval()
    if q_model.config.tie_embeddings:
        q_model.lm_head.weight = q_model.tok_emb.weight
    for block in q_model.blocks:
        block.attn.w_q = Int8WeightOnlyLinear(block.attn.w_q)  # type: ignore[assignment]
        block.attn.w_k = Int8WeightOnlyLinear(block.attn.w_k)  # type: ignore[assignment]
        block.attn.w_v = Int8WeightOnlyLinear(block.attn.w_v)  # type: ignore[assignment]
        block.attn.w_o = Int8WeightOnlyLinear(block.attn.w_o)  # type: ignore[assignment]
        block.ffn.fc1 = Int8WeightOnlyLinear(block.ffn.fc1)  # type: ignore[assignment]
        block.ffn.fc2 = Int8WeightOnlyLinear(block.ffn.fc2)  # type: ignore[assignment]
    return q_model


def model_storage_bytes(model: nn.Module) -> int:
    """Unique parameter + persistent buffer storage bytes (avoids double-counting tied weights)."""
    seen_ptrs: set[int] = set()
    total = 0
    for t in model.state_dict().values():
        ptr = t.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        total += t.numel() * t.element_size()
    return total
