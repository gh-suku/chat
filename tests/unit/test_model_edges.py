"""Edge-case, safetensors serialization, and profiler tests for PIXIRModel (Day 11)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import count_params  # noqa: E402
import profile_model  # noqa: E402
from pixir.model.config import PIXIRConfig  # noqa: E402
from pixir.model.transformer import PIXIRModel  # noqa: E402

BASELINE_CONFIG = REPO_ROOT / "configs" / "model_4180k.yaml"


@pytest.mark.parametrize(("batch", "seq_len"), [(1, 1), (1, 512), (8, 1), (8, 32)])
def test_model_edge_shapes_forward_clean(batch: int, seq_len: int) -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel.from_config(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (batch, seq_len), dtype=torch.long)
    with torch.no_grad():
        logits, loss = model(x)
    assert loss is None
    assert logits.shape == (batch, seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("bad_seq_len", [0, 513])
def test_model_rejects_invalid_sequence_lengths(bad_seq_len: int) -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel.from_config(cfg).eval()
    x = torch.ones((1, bad_seq_len), dtype=torch.long)
    with pytest.raises(ValueError, match="out of valid range"):
        model(x)


def test_safetensors_save_load_preserves_tied_weights_and_exact_logits(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel.from_config(cfg).eval()

    out_dir = tmp_path / "hf_fp32"
    saved = model.save_pretrained_like(out_dir)
    weights_path = Path(saved["model_safetensors"])
    cfg_path = Path(saved["config_json"])
    assert weights_path.is_file()
    assert cfg_path.is_file()

    # File size must NOT duplicate the tied embedding matrix (4,186,992 * 4 = 16.75 MB).
    size_bytes = weights_path.stat().st_size
    expected_tensor_bytes = 4_186_992 * 4
    assert expected_tensor_bytes < size_bytes < expected_tensor_bytes + 64 * 1024

    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert meta["total_trainable_params"] == 4_186_992
    assert meta["config_hash"] == cfg.config_hash()

    reloaded = PIXIRModel.load_pretrained_like(out_dir).eval()
    assert reloaded.tok_emb.weight is reloaded.lm_head.weight
    assert count_params.count_module_params(reloaded)["total_trainable"] == 4_186_992

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    with torch.no_grad():
        orig_logits, _ = model(x)
        new_logits, _ = reloaded(x)
    assert torch.equal(orig_logits, new_logits)

    # FP16 export is half the FP32 size and reloads cleanly
    fp16_dir = tmp_path / "hf_fp16"
    fp16_saved = model.save_pretrained_like(fp16_dir, dtype=torch.float16)
    fp16_size = Path(fp16_saved["model_safetensors"]).stat().st_size
    assert fp16_size < 9 * 1024 * 1024
    reloaded_fp16 = PIXIRModel.load_pretrained_like(fp16_dir, dtype=torch.float16).eval()
    assert reloaded_fp16.tok_emb.weight.dtype == torch.float16
    assert reloaded_fp16.tok_emb.weight is reloaded_fp16.lm_head.weight


def test_safetensors_load_validation_and_untied_roundtrip(tmp_path: Path) -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    with pytest.raises(FileNotFoundError, match="config.json"):
        PIXIRModel.load_pretrained_like(tmp_path / "empty")

    model = PIXIRModel.from_config(cfg).eval()
    bad_dir = tmp_path / "bad_extra"
    model.save_pretrained_like(bad_dir)
    state = model.dedup_state_dict()
    state["rogue.weight"] = torch.zeros(2, 2)
    save_file(state, str(bad_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Unexpected keys"):
        PIXIRModel.load_pretrained_like(bad_dir)

    # Missing real tensor rejected cleanly
    bad_missing = tmp_path / "bad_missing"
    model.save_pretrained_like(bad_missing)
    state_miss = model.dedup_state_dict()
    state_miss.pop("ln_f.weight")
    save_file(state_miss, str(bad_missing / "model.safetensors"))
    with pytest.raises(ValueError, match="lm_head.weight"):
        PIXIRModel.load_pretrained_like(bad_missing)

    # Untied model round-trips with strict=True
    untied_cfg = PIXIRConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, vocab_size=64, tie_embeddings=False)
    untied = PIXIRModel.from_config(untied_cfg).eval()
    untied_dir = tmp_path / "untied"
    untied.save_pretrained_like(untied_dir)
    untied_reloaded = PIXIRModel.load_pretrained_like(untied_dir).eval()
    assert untied_reloaded.tok_emb.weight is not untied_reloaded.lm_head.weight
    x = torch.randint(0, 64, (1, 8), dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(untied(x)[0], untied_reloaded(x)[0])


def test_profile_model_estimator_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    m = profile_model.estimate_memory(cfg, batch_size=1, seq_len=512, dtype_bytes=4)
    assert m["params_mib"] == pytest.approx(4_186_992 * 4 / (1024**2))
    assert m["adamw_mib"] == pytest.approx(4_186_992 * 8 / (1024**2))
    assert m["kv_cache_mib"] == pytest.approx(4.50)

    rc = profile_model.main(["--config", str(BASELINE_CONFIG)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "4,186,992" in out
    assert "d_ff=744" in out
    assert "2.25 MiB" in out
