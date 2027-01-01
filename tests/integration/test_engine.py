"""Integration tests for Phase 5 Day 26 PIXIREngine (mocked HF load + isolation)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
import torch

from pixir.inference.engine import PIXIREngine
from pixir.inference.sampling import SamplingConfig
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


def _make_local_hf_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "hf_bundle"
    corpus = [
        "User: Hello world!\nAssistant: Hi there, how can I help you?",
        "User: Fix grammar.\nAssistant: I had an apple yesterday.",
    ] * 10
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1, show_progress=False)
    tok = train_bpe_from_iterator(corpus, bpe_cfg)
    save_tokenizer_artifacts(tok, bpe_cfg, bundle)

    torch.manual_seed(42)
    cfg = PIXIRConfig(
        name="pixir-engine-test",
        vocab_size=tok.get_vocab_size(),
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    PIXIRModel.from_config(cfg).save_pretrained_like(bundle)
    return bundle


def test_engine_from_hf_mock_health_and_zero_cross_request_leakage(tmp_path: Path) -> None:
    bundle = _make_local_hf_bundle(tmp_path)
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_downloader(repo_id: str, **kwargs: object) -> Path:
        calls.append((repo_id, kwargs))
        return bundle

    engine = PIXIREngine.from_hf(
        "Sudhanshuu/pixir-4180k",
        revision="v0.2-instruct",
        device="cpu",
        downloader=fake_downloader,
    )
    assert calls == [("Sudhanshuu/pixir-4180k", {"revision": "v0.2-instruct"})]

    health = engine.health_info()
    assert health["ready"] is True
    assert health["version"] == "v0.2-instruct"
    assert health["context_length"] == 32
    assert health["kv_cache_bytes"] > 0

    cfg = SamplingConfig(max_new_tokens=8, temperature=0.0, penalize_prompt=False)

    # First run on target prompt.
    baseline = engine.generate("Fix grammar.", cfg, format_chat=True, user_input="i has apple")
    assert engine.last_stats["generated_tokens"] == baseline.generated_token_count

    # Run a completely different prompt in between (different user).
    _ = engine.generate("Tell me a long unrelated story about oceans and stars.", cfg, format_chat=True)

    # Re-run target prompt: must match baseline bit-for-bit (zero cross-user KV leakage!).
    repeat = engine.generate("Fix grammar.", cfg, format_chat=True, user_input="i has apple")
    assert repeat.token_ids == baseline.token_ids
    assert repeat.text == baseline.text

    # Explicit reset zeros all underlying cache buffers.
    engine.reset(zero_memory=True)
    for k_buf, v_buf in zip(engine._kv_cache._k, engine._kv_cache._v):
        assert int(torch.count_nonzero(k_buf).item()) == 0
        assert int(torch.count_nonzero(v_buf).item()) == 0


def test_engine_early_stream_close_and_concurrent_threads_stay_isolated(tmp_path: Path) -> None:
    bundle = _make_local_hf_bundle(tmp_path)
    engine = PIXIREngine.from_local(bundle, device="cpu", version_tag="test")
    cfg = SamplingConfig(max_new_tokens=10, temperature=0.0)

    expected_a = engine.generate("Alpha prompt", cfg).text
    expected_b = engine.generate("Beta prompt", cfg).text

    # Early close of stream iterator must release lock and leave cache clean.
    stream = engine.stream_generate("Alpha prompt", cfg)
    _ = next(stream, None)
    stream.close()

    # Concurrent threads running alternating prompts must produce exact isolated outputs.
    errors: list[BaseException] = []
    results_a: list[str] = []
    results_b: list[str] = []

    def worker(prompt: str, out: list[str]) -> None:
        try:
            for _ in range(3):
                out.append("".join(engine.stream_generate(prompt, cfg)))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("Alpha prompt", results_a))
    t2 = threading.Thread(target=worker, args=("Beta prompt", results_b))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    assert results_a == [expected_a] * 3
    assert results_b == [expected_b] * 3


def test_engine_rejects_mismatched_vocab(tmp_path: Path) -> None:
    bundle = _make_local_hf_bundle(tmp_path)
    cfg_path = bundle / "config.json"
    import json

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["vocab_size"] = 999
    # Expect model load mismatch or vocab mismatch cleanly.
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        PIXIREngine.from_local(bundle, device="cpu")
