"""Full PIXIR-4180K Decoder-Only Transformer with tied embeddings and GPT init."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from pixir.model.attention import PastKV
from pixir.model.block import DecoderBlock
from pixir.model.config import PIXIRConfig
from pixir.model.embeddings import TokenEmbedding

if TYPE_CHECKING:
    from pixir.inference.kv_cache import KVCache


class PIXIRModel(nn.Module):
    """From-scratch Decoder-Only Transformer (``PIXIR-4180K``).

    Architecture (locked via ADR-007):
        - ``TokenEmbedding``: ``[B, T] -> [B, T, 192]`` (no additive pos emb)
        - ``6 × DecoderBlock``: Pre-LN + manual causal MHA (RoPE on Q/K) + GELU FFN (`d_ff=744`)
        - Final ``LayerNorm``: ``ln_f``
        - Tied LM Head: ``lm_head.weight`` shares exact storage with ``tok_emb.weight``
          (``F.linear(x, tok_emb.weight)`` with ``0`` extra trainable params)
    """

    def __init__(self, config: PIXIRConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = TokenEmbedding(config)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
            bias=config.ln_bias,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply GPT-style normal init with scaled residual output projections."""
        for name, module in self.named_modules():
            # Skip re-initializing lm_head when tied so shared storage is initialized once.
            if self.config.tie_embeddings and name == "lm_head":
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Scale residual output projections by 1 / sqrt(2 * n_layers) to stabilize deep stacks.
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        past_kvs: Sequence[PastKV | None] | None = None,
        use_cache: bool = False,
        kv_cache: KVCache | None = None,
        ignore_index: int = -100,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[PastKV]]
    ):
        """Forward pass returning ``(logits, loss)`` or ``(logits, loss, present_kvs)``.

        Args:
            token_ids: Integer token IDs of shape ``[B, T]`` (``torch.long``).
            targets: Optional next-token target IDs of shape ``[B, T]`` (``torch.long``).
            past_kvs: Optional per-layer cached ``(k, v)`` tuples of length ``n_layers``.
            use_cache: Return updated per-layer ``(k, v)`` tuples when True.
            kv_cache: Optional Phase 5 pre-allocated ``KVCache`` (mutated in place).
            ignore_index: Target index ignored by cross-entropy loss (default ``-100``).
        """
        if kv_cache is not None and (past_kvs is not None or use_cache):
            raise ValueError("Pass either kv_cache or past_kvs/use_cache, not both.")
        if past_kvs is not None and len(past_kvs) != self.config.n_layers:
            raise ValueError(
                f"past_kvs must have length n_layers={self.config.n_layers}, got {len(past_kvs)}."
            )

        x = self.drop(self.tok_emb(token_ids))
        present_kvs: list[PastKV] = []

        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_kvs[layer_idx] if past_kvs is not None else None
            if use_cache:
                x, present_kv = block(x, past_kv=layer_past, use_cache=True)
                present_kvs.append(present_kv)
            else:
                x = block(
                    x,
                    past_kv=layer_past,
                    use_cache=False,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx if kv_cache is not None else None,
                )

        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"token_ids shape {tuple(token_ids.shape)}."
                )
            if targets.dtype != torch.long:
                raise ValueError(f"targets must have dtype torch.long, got {targets.dtype}.")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @classmethod
    def from_config(cls, config: PIXIRConfig) -> PIXIRModel:
        """Instantiate a fresh ``PIXIRModel`` from a ``PIXIRConfig``."""
        return cls(config)

    def set_attn_backend(self, backend: str) -> None:
        """Set attention backend (``'manual'`` or ``'sdpa'``) on every decoder block."""
        for block in self.blocks:
            block.attn.set_attn_backend(backend)

    def dedup_state_dict(self, *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Return a safetensors-safe state dict without duplicating tied weights."""
        state: dict[str, torch.Tensor] = {}
        for name, tensor in self.state_dict().items():
            # Omit tied alias so safetensors neither errors on shared memory nor bloats the file.
            if self.config.tie_embeddings and name == "lm_head.weight":
                continue
            out = tensor.detach().cpu()
            if dtype is not None and out.is_floating_point():
                out = out.to(dtype=dtype)
            state[name] = out.contiguous()
        return state

    def save_pretrained_like(
        self,
        output_dir: str | Path,
        *,
        dtype: torch.dtype | None = None,
    ) -> dict[str, str]:
        """Atomically save ``model.safetensors`` and ``config.json`` without tied-weight bloat."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        weights_path = out_dir / "model.safetensors"
        weights_tmp = out_dir / "model.safetensors.tmp"
        safetensors_save_file(self.dedup_state_dict(dtype=dtype), str(weights_tmp))
        weights_tmp.replace(weights_path)

        cfg_payload: dict[str, Any] = self.config.to_dict()
        cfg_payload["config_hash"] = self.config.config_hash()
        cfg_payload["total_trainable_params"] = self.config.expected_param_breakdown()[
            "total_trainable"
        ]

        cfg_path = out_dir / "config.json"
        cfg_tmp = out_dir / "config.json.tmp"
        cfg_tmp.write_text(
            json.dumps(cfg_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        cfg_tmp.replace(cfg_path)

        return {
            "model_safetensors": str(weights_path),
            "config_json": str(cfg_path),
        }

    @classmethod
    def load_pretrained_like(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> PIXIRModel:
        """Load ``model.safetensors`` and ``config.json`` while restoring tied embeddings."""
        directory = Path(model_dir)
        cfg_path = directory / "config.json"
        weights_path = directory / "model.safetensors"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing model config: {cfg_path}")
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing model weights: {weights_path}")

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"config.json in {directory} must be a JSON object.")
        raw_cfg.pop("config_hash", None)
        raw_cfg.pop("total_trainable_params", None)
        config = PIXIRConfig.from_dict(raw_cfg)

        model = cls.from_config(config)
        state = safetensors_load_file(str(weights_path), device="cpu")

        if config.tie_embeddings:
            incompatible = model.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(
                    f"Unexpected keys in {weights_path}: {incompatible.unexpected_keys}"
                )
            if incompatible.missing_keys != ["lm_head.weight"]:
                raise ValueError(
                    f"Expected only ['lm_head.weight'] missing for tied model, "
                    f"got {incompatible.missing_keys}."
                )
            model.lm_head.weight = model.tok_emb.weight
        else:
            model.load_state_dict(state, strict=True)

        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        return model
