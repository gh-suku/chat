"""Unit tests for PIXIR YAML configuration schema and strict loader."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
import yaml

from pixir.utils.config import ConfigError, config_from_dict, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_CONFIG = REPO_ROOT / "configs" / "model_4180k.yaml"


def _valid_raw_config() -> dict[str, Any]:
    return {
        "model": {
            "name": "pixir-4180k",
            "vocab_size": 8192,
            "d_model": 192,
            "n_layers": 6,
            "n_heads": 6,
            "d_ff": 736,
            "max_seq_len": 512,
            "dropout": 0.0,
            "rope_theta": 10000.0,
            "layer_norm_eps": 1.0e-5,
            "use_bias": True,
            "ln_bias": True,
            "tie_embeddings": True,
        },
        "tokenizer": {
            "vocab_size": 8192,
            "bos_token": "<BOS>",
            "eos_token": "<EOS>",
            "pad_token": "<PAD>",
            "unk_token": "<UNK>",
        },
        "project": {
            "hf_repo_id": "Sudhanshuu/pixir-4180k",
            "seed": 42,
        },
    }


def test_load_baseline_config_yaml() -> None:
    cfg = load_config(BASELINE_CONFIG)
    assert cfg.model.name == "pixir-4180k"
    assert cfg.model.vocab_size == 8192
    assert cfg.model.d_model == 192
    assert cfg.model.n_layers == 6
    assert cfg.model.n_heads == 6
    assert cfg.model.d_head == 32
    assert cfg.model.d_ff == 744
    assert cfg.model.max_seq_len == 512
    assert cfg.model.dropout == 0.0
    assert cfg.model.rope_theta == 10000.0
    assert cfg.model.layer_norm_eps == 1.0e-5
    assert cfg.model.use_bias is True
    assert cfg.model.ln_bias is True
    assert cfg.model.tie_embeddings is True
    assert cfg.tokenizer.vocab_size == 8192
    assert cfg.tokenizer.bos_token == "<BOS>"
    assert cfg.tokenizer.eos_token == "<EOS>"
    assert cfg.tokenizer.pad_token == "<PAD>"
    assert cfg.tokenizer.unk_token == "<UNK>"
    assert cfg.project.hf_repo_id == "Sudhanshuu/pixir-4180k"
    assert cfg.project.seed == 42


def test_round_trip_yaml_and_to_dict(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    cfg_file = tmp_path / "model.yaml"
    cfg_file.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(cfg_file)
    assert config_from_dict(cfg.to_dict()) == cfg


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_malformed_yaml_raises_config_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("model: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Failed to parse YAML"):
        load_config(bad_file)


def test_unsafe_yaml_tag_rejected(tmp_path: Path) -> None:
    unsafe_file = tmp_path / "unsafe.yaml"
    unsafe_file.write_text("!!python/object/apply:os.system ['echo pwn']\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Failed to parse YAML"):
        load_config(unsafe_file)


@pytest.mark.parametrize("content", ["", "- item1\n- item2\n", "42\n"])
def test_non_mapping_root_raises_config_error(tmp_path: Path, content: str) -> None:
    cfg_file = tmp_path / "root.yaml"
    cfg_file.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match="Expected mapping at 'root'"):
        load_config(cfg_file)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        (None, "model"),
        (None, "tokenizer"),
        (None, "project"),
        ("model", "d_model"),
        ("model", "tie_embeddings"),
        ("tokenizer", "eos_token"),
        ("project", "seed"),
    ],
)
def test_missing_required_key_raises_config_error(section: str | None, key: str) -> None:
    raw = _valid_raw_config()
    if section is None:
        del raw[key]
    else:
        del raw[section][key]
    with pytest.raises(ConfigError, match="Missing required key"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        (None, "extra_root"),
        ("model", "d_modl"),
        ("tokenizer", "max_vocab"),
        ("project", "r2_bucket"),
    ],
)
def test_unknown_key_raises_config_error(section: str | None, key: str) -> None:
    raw = _valid_raw_config()
    if section is None:
        raw[key] = 1
    else:
        raw[section][key] = 1
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("model", "d_model", True),
        ("model", "n_layers", "6"),
        ("model", "vocab_size", 8192.0),
        ("model", "dropout", False),
        ("model", "rope_theta", "10000"),
        ("model", "use_bias", 1),
        ("model", "name", "   "),
        ("tokenizer", "pad_token", ""),
        ("project", "hf_repo_id", 123),
        ("project", "seed", True),
    ],
)
def test_invalid_field_types_rejected(section: str, key: str, bad_value: Any) -> None:
    raw = _valid_raw_config()
    raw[section][key] = bad_value
    with pytest.raises(ConfigError):
        config_from_dict(raw)


def test_int_accepted_for_float_fields() -> None:
    raw = _valid_raw_config()
    raw["model"]["rope_theta"] = 10000
    raw["model"]["dropout"] = 0
    cfg = config_from_dict(raw)
    assert isinstance(cfg.model.rope_theta, float)
    assert cfg.model.rope_theta == 10000.0
    assert isinstance(cfg.model.dropout, float)
    assert cfg.model.dropout == 0.0


def test_non_mapping_section_rejected() -> None:
    raw = _valid_raw_config()
    raw["model"] = ["not", "a", "mapping"]
    with pytest.raises(ConfigError, match="Expected mapping at 'model'"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("mutator", "expected_msg"),
    [
        (lambda r: r["model"].__setitem__("d_model", 0), "must be > 0"),
        (lambda r: r["model"].__setitem__("n_layers", -1), "must be > 0"),
        (lambda r: r["model"].__setitem__("d_ff", 0), "must be > 0"),
        (lambda r: r["model"].__setitem__("max_seq_len", 0), "must be > 0"),
        (lambda r: r["model"].__setitem__("n_heads", 5), "divisible"),
        (
            lambda r: (
                r["model"].__setitem__("d_model", 6),
                r["model"].__setitem__("n_heads", 2),
            ),
            "even for RoPE",
        ),
        (lambda r: r["model"].__setitem__("dropout", -0.1), "dropout"),
        (lambda r: r["model"].__setitem__("dropout", 1.0), "dropout"),
        (lambda r: r["model"].__setitem__("rope_theta", 0.0), "rope_theta"),
        (lambda r: r["model"].__setitem__("layer_norm_eps", 0.0), "layer_norm_eps"),
        (lambda r: r["tokenizer"].__setitem__("unk_token", "<PAD>"), "distinct"),
        (lambda r: r["tokenizer"].__setitem__("vocab_size", 4096), "Vocabulary mismatch"),
        (lambda r: r["project"].__setitem__("seed", -1), "seed"),
    ],
)
def test_config_invariants_enforced(mutator: Any, expected_msg: str) -> None:
    raw = copy.deepcopy(_valid_raw_config())
    mutator(raw)
    with pytest.raises(ConfigError, match=expected_msg):
        config_from_dict(raw)


def test_configs_are_immutable() -> None:
    cfg = load_config(BASELINE_CONFIG)
    with pytest.raises(FrozenInstanceError):
        cfg.model = cfg.model  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.model.d_model = 256  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.tokenizer.vocab_size = 4096  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.project.seed = 99  # type: ignore[misc]
