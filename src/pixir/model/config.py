"""Model configuration dataclass and analytical parameter/memory helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pixir.utils.config import ExperimentConfig, load_config


def _require_bool_field(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a bool, got {type(value).__name__}.")


def _require_pos_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{name}' must be a positive int, got {value!r}.")


def _require_real(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a float, got {type(value).__name__}.")


@dataclass(frozen=True)
class PIXIRConfig:
    """Validated immutable hyperparameters for ``PIXIR-4180K``."""

    name: str = "pixir-4180k"
    vocab_size: int = 8192
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 736
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1.0e-5
    use_bias: bool = True
    ln_bias: bool = True
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("'name' must be a non-empty string.")
        for field_name in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len"):
            _require_pos_int(field_name, getattr(self, field_name))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"'d_model' ({self.d_model}) must be divisible by 'n_heads' ({self.n_heads})."
            )
        if self.d_head % 2 != 0:
            raise ValueError(
                f"Head dimension d_head ({self.d_head}) must be even for RoPE pair rotation."
            )
        _require_real("dropout", self.dropout)
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"'dropout' must be in [0.0, 1.0), got {self.dropout}.")
        _require_real("rope_theta", self.rope_theta)
        if self.rope_theta <= 0.0:
            raise ValueError(f"'rope_theta' must be > 0, got {self.rope_theta}.")
        _require_real("layer_norm_eps", self.layer_norm_eps)
        if self.layer_norm_eps <= 0.0:
            raise ValueError(f"'layer_norm_eps' must be > 0, got {self.layer_norm_eps}.")
        _require_bool_field("use_bias", self.use_bias)
        _require_bool_field("ln_bias", self.ln_bias)
        _require_bool_field("tie_embeddings", self.tie_embeddings)

    @property
    def d_head(self) -> int:
        """Per-head attention dimension."""
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable dictionary of model hyperparameters."""
        return asdict(self)

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the canonical config JSON."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def kv_cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Bytes required per cached token across all layers (batch size = 1)."""
        _require_pos_int("dtype_bytes", dtype_bytes)
        return 2 * self.n_layers * self.n_heads * self.d_head * dtype_bytes

    def expected_param_breakdown(self) -> dict[str, int]:
        """Analytically compute exact trainable parameter counts (no double-counting)."""
        d = self.d_model
        v = self.vocab_size
        ff = self.d_ff
        linear_bias = 1 if self.use_bias else 0
        ln_mult = 2 if self.ln_bias else 1

        tok_emb = v * d
        lm_head_extra = 0 if self.tie_embeddings else v * d
        # 4 projections per attention layer: Wq, Wk, Wv, Wo (d -> d)
        attn_per_block = 4 * (d * d + linear_bias * d)
        # 2-layer FFN: fc1 (d -> d_ff) and fc2 (d_ff -> d)
        ffn_per_block = (d * ff + linear_bias * ff) + (ff * d + linear_bias * d)
        # 2 LayerNorms per block: ln1 and ln2
        ln_per_block = 2 * ln_mult * d
        per_block = attn_per_block + ffn_per_block + ln_per_block
        all_blocks = self.n_layers * per_block
        final_ln = ln_mult * d
        total_trainable = tok_emb + all_blocks + final_ln + lm_head_extra

        return {
            "tok_emb": tok_emb,
            "attn_per_block": attn_per_block,
            "ffn_per_block": ffn_per_block,
            "ln_per_block": ln_per_block,
            "per_block": per_block,
            "all_blocks": all_blocks,
            "final_ln": final_ln,
            "lm_head_extra": lm_head_extra,
            "total_trainable": total_trainable,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PIXIRConfig:
        """Construct and validate a ``PIXIRConfig`` from a dictionary."""
        return cls(**dict(data))

    @classmethod
    def from_experiment_config(cls, cfg: ExperimentConfig) -> PIXIRConfig:
        """Extract a ``PIXIRConfig`` from a loaded ``ExperimentConfig``."""
        return cls.from_dict(asdict(cfg.model))

    @classmethod
    def from_yaml(cls, path: str | Path) -> PIXIRConfig:
        """Load a ``PIXIRConfig`` from a project YAML configuration file."""
        return cls.from_experiment_config(load_config(path))
