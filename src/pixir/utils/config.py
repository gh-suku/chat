"""YAML configuration schema and strict loader for PIXIR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed, or invalid."""


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"Expected mapping at '{path}', got {type(value).__name__}.")
    return value


def _check_keys(
    mapping: Mapping[str, Any],
    required_keys: set[str],
    section: str,
) -> None:
    keys = set(mapping.keys())
    missing = sorted(required_keys - keys)
    if missing:
        raise ConfigError(f"Missing required key(s) in '{section}': {', '.join(missing)}.")
    unknown = sorted(keys - required_keys)
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section}': {', '.join(unknown)}.")


def _require_str(mapping: Mapping[str, Any], key: str, section: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise ConfigError(
            f"Expected str for '{section}.{key}', got {type(value).__name__}."
        )
    if not value.strip():
        raise ConfigError(f"'{section}.{key}' must be a non-empty string.")
    return value


def _require_bool(mapping: Mapping[str, Any], key: str, section: str) -> bool:
    value = mapping[key]
    if not isinstance(value, bool):
        raise ConfigError(
            f"Expected bool for '{section}.{key}', got {type(value).__name__}."
        )
    return value


def _require_int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    value = mapping[key]
    # bool is a subclass of int in Python; reject booleans explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Expected int for '{section}.{key}', got {type(value).__name__}."
        )
    return value


def _require_float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"Expected float for '{section}.{key}', got {type(value).__name__}."
        )
    return float(value)


@dataclass(frozen=True)
class ModelConfig:
    """Immutable architecture hyperparameters for a PIXIR Transformer."""

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    dropout: float
    rope_theta: float
    layer_norm_eps: float
    use_bias: bool
    ln_bias: bool
    tie_embeddings: bool

    def __post_init__(self) -> None:
        for field_name in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len"):
            if getattr(self, field_name) <= 0:
                raise ConfigError(f"'model.{field_name}' must be > 0.")
        if self.d_model % self.n_heads != 0:
            raise ConfigError(
                f"'model.d_model' ({self.d_model}) must be divisible by "
                f"'model.n_heads' ({self.n_heads})."
            )
        if self.d_head % 2 != 0:
            raise ConfigError(
                f"Head dimension d_head ({self.d_head}) must be even for RoPE pair rotation."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigError(f"'model.dropout' must be in [0.0, 1.0), got {self.dropout}.")
        if self.rope_theta <= 0.0:
            raise ConfigError(f"'model.rope_theta' must be > 0, got {self.rope_theta}.")
        if self.layer_norm_eps <= 0.0:
            raise ConfigError(
                f"'model.layer_norm_eps' must be > 0, got {self.layer_norm_eps}."
            )

    @property
    def d_head(self) -> int:
        """Per-head projection dimension."""
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class TokenizerConfig:
    """Immutable configuration for the custom UTF-8 BPE tokenizer."""

    vocab_size: int
    bos_token: str
    eos_token: str
    pad_token: str
    unk_token: str

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ConfigError("'tokenizer.vocab_size' must be > 0.")
        specials = [self.bos_token, self.eos_token, self.pad_token, self.unk_token]
        if len(set(specials)) != len(specials):
            raise ConfigError("All tokenizer special tokens must be distinct.")


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable project metadata and reproducibility settings."""

    hf_repo_id: str
    seed: int

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ConfigError(f"'project.seed' must be >= 0, got {self.seed}.")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level immutable configuration loaded from YAML."""

    model: ModelConfig
    tokenizer: TokenizerConfig
    project: ProjectConfig

    def __post_init__(self) -> None:
        if self.model.vocab_size != self.tokenizer.vocab_size:
            raise ConfigError(
                f"Vocabulary mismatch: model.vocab_size ({self.model.vocab_size}) "
                f"!= tokenizer.vocab_size ({self.tokenizer.vocab_size})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary snapshot suitable for serialization."""
        return asdict(self)


_ROOT_KEYS = {"model", "tokenizer", "project"}
_MODEL_KEYS = {
    "name",
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "d_ff",
    "max_seq_len",
    "dropout",
    "rope_theta",
    "layer_norm_eps",
    "use_bias",
    "ln_bias",
    "tie_embeddings",
}
_TOKENIZER_KEYS = {"vocab_size", "bos_token", "eos_token", "pad_token", "unk_token"}
_PROJECT_KEYS = {"hf_repo_id", "seed"}


def config_from_dict(raw: Mapping[str, Any]) -> ExperimentConfig:
    """Validate and construct an immutable ExperimentConfig from a mapping."""
    root = _require_mapping(raw, "root")
    _check_keys(root, _ROOT_KEYS, "root")

    model_raw = _require_mapping(root["model"], "model")
    _check_keys(model_raw, _MODEL_KEYS, "model")
    model = ModelConfig(
        name=_require_str(model_raw, "name", "model"),
        vocab_size=_require_int(model_raw, "vocab_size", "model"),
        d_model=_require_int(model_raw, "d_model", "model"),
        n_layers=_require_int(model_raw, "n_layers", "model"),
        n_heads=_require_int(model_raw, "n_heads", "model"),
        d_ff=_require_int(model_raw, "d_ff", "model"),
        max_seq_len=_require_int(model_raw, "max_seq_len", "model"),
        dropout=_require_float(model_raw, "dropout", "model"),
        rope_theta=_require_float(model_raw, "rope_theta", "model"),
        layer_norm_eps=_require_float(model_raw, "layer_norm_eps", "model"),
        use_bias=_require_bool(model_raw, "use_bias", "model"),
        ln_bias=_require_bool(model_raw, "ln_bias", "model"),
        tie_embeddings=_require_bool(model_raw, "tie_embeddings", "model"),
    )

    tok_raw = _require_mapping(root["tokenizer"], "tokenizer")
    _check_keys(tok_raw, _TOKENIZER_KEYS, "tokenizer")
    tokenizer = TokenizerConfig(
        vocab_size=_require_int(tok_raw, "vocab_size", "tokenizer"),
        bos_token=_require_str(tok_raw, "bos_token", "tokenizer"),
        eos_token=_require_str(tok_raw, "eos_token", "tokenizer"),
        pad_token=_require_str(tok_raw, "pad_token", "tokenizer"),
        unk_token=_require_str(tok_raw, "unk_token", "tokenizer"),
    )

    proj_raw = _require_mapping(root["project"], "project")
    _check_keys(proj_raw, _PROJECT_KEYS, "project")
    project = ProjectConfig(
        hf_repo_id=_require_str(proj_raw, "hf_repo_id", "project"),
        seed=_require_int(proj_raw, "seed", "project"),
    )

    return ExperimentConfig(model=model, tokenizer=tokenizer, project=project)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file.

    Uses ``yaml.safe_load`` so arbitrary Python objects cannot be constructed.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        raw_text = cfg_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in '{cfg_path}': {exc}") from exc
    return config_from_dict(data)
