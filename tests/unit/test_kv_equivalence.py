"""Critical Phase 5 Day 24 KV-cache numerical equivalence tests (FP32 max_abs_diff < 1e-4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixir.inference.generator import generate, generate_cached, stream_generate_cached
from pixir.inference.kv_cache import KVCache
from pixir.inference.sampling import SamplingConfig
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


def _tiny_model(max_seq_len: int = 32, vocab_size: int = 280) -> PIXIRModel:
    torch.manual_seed(42)
    cfg = PIXIRConfig(
        vocab_size=vocab_size,
        d_model=48,
        n_layers=3,
        n_heads=6,
        d_ff=96,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    return PIXIRModel.from_config(cfg).eval()


@pytest.mark.parametrize("batch_size,prompt_len,decode_steps", [(1, 1, 8), (1, 7, 10), (2, 5, 8), (2, 12, 6)])
def test_kv_cached_logits_match_full_uncached_recompute_fp32(
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
) -> None:
    model = _tiny_model(max_seq_len=32, vocab_size=128)
    cache = KVCache.from_config(model.config, batch_size=batch_size, dtype=torch.float32)

    torch.manual_seed(100 + batch_size + prompt_len)
    full_seq = torch.randint(0, 128, (batch_size, prompt_len + decode_steps), dtype=torch.long)

    with torch.no_grad():
        ref_logits, _ = model(full_seq)

        # Prefill prompt [0 : prompt_len]
        prefill_logits, _ = model(full_seq[:, :prompt_len], kv_cache=cache)
        max_diff_prefill = float((prefill_logits - ref_logits[:, :prompt_len, :]).abs().max().item())
        assert max_diff_prefill < 1e-4, f"Prefill max_abs_diff={max_diff_prefill}"
        assert cache.seq_len == prompt_len

        # Incremental T=1 decode steps
        for step in range(decode_steps):
            pos = prompt_len + step
            step_logits, _ = model(full_seq[:, pos : pos + 1], kv_cache=cache)
            diff = float((step_logits[:, 0, :] - ref_logits[:, pos, :]).abs().max().item())
            assert diff < 1e-4, f"Decode step {step} (pos={pos}) max_abs_diff={diff}"
            assert cache.seq_len == pos + 1


def test_kv_cached_generation_matches_uncached_exactly_and_rejects_mixed_flags(tmp_path: Path) -> None:
    corpus = ["Hello world! Testing cached vs non-cached greedy generation 😀."] * 10
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1, show_progress=False)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)
    model = _tiny_model(max_seq_len=32, vocab_size=tok.vocab_size)

    cfg = SamplingConfig(max_new_tokens=12, temperature=0.0, repetition_penalty=1.1, penalize_prompt=False)
    uncached = generate(model, tok, "Hello world", cfg)
    cached = generate_cached(model, tok, "Hello world", cfg)
    streamed_cached = "".join(stream_generate_cached(model, tok, "Hello world", cfg))

    assert cached.token_ids == uncached.token_ids
    assert cached.text == uncached.text == streamed_cached
    assert cached.stopped_reason == uncached.stopped_reason

    # Passing both kv_cache and use_cache/past_kvs raises cleanly.
    cache = KVCache.from_config(model.config, batch_size=1)
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with pytest.raises(ValueError, match="not both"):
        model(x, kv_cache=cache, use_cache=True)
