"""Unit tests for Phase 5 Day 22 sampling primitives and baseline streaming generator."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixir.inference.generator import (
    UTF8StreamDecoder,
    generate,
    resolve_prompt_ids,
    stream_generate,
)
from pixir.inference.sampling import (
    SamplingConfig,
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
    compute_filtered_probs,
    sample_next_token,
)
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


def _tiny_tok_and_model(tmp_path: Path, max_seq_len: int = 16) -> tuple[PIXIRTokenizer, PIXIRModel]:
    corpus = [
        "Hello world! Testing UTF-8 emoji 😀🚀 and café résumé.",
        "The quick brown fox jumps over the lazy dog.",
    ] * 10
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1, show_progress=False)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)

    cfg = PIXIRConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    torch.manual_seed(42)
    return tok, PIXIRModel.from_config(cfg)


def test_sampling_config_validation() -> None:
    assert SamplingConfig().penalize_prompt is False
    with pytest.raises(ValueError, match="max_new_tokens"):
        SamplingConfig(max_new_tokens=-1)
    with pytest.raises(ValueError, match="temperature"):
        SamplingConfig(temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        SamplingConfig(top_k=-2)
    with pytest.raises(ValueError, match="top_p"):
        SamplingConfig(top_p=0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        SamplingConfig(repetition_penalty=0.9)


def test_greedy_top_k_1_and_determinism() -> None:
    logits = torch.tensor([0.5, 3.2, -1.0, 2.7, 0.1])
    greedy_cfg = SamplingConfig(temperature=0.0)
    topk1_cfg = SamplingConfig(temperature=0.9, top_k=1, seed=7)
    nosample_cfg = SamplingConfig(temperature=1.5, do_sample=False)

    assert sample_next_token(logits, greedy_cfg) == 1
    assert sample_next_token(logits, topk1_cfg) == 1
    assert sample_next_token(logits, nosample_cfg) == 1

    # Local generator gives exact reproducible sampling without touching global RNG.
    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)
    s_cfg = SamplingConfig(temperature=1.0, top_k=4, top_p=0.95)
    seq_a = [sample_next_token(logits, s_cfg, generator=gen_a) for _ in range(10)]
    seq_b = [sample_next_token(logits, s_cfg, generator=gen_b) for _ in range(10)]
    assert seq_a == seq_b


def test_top_k_top_p_temperature_and_probability_invariants() -> None:
    logits = torch.tensor([4.0, 2.0, 1.0, 0.0, -5.0])

    # Temperature scaling
    assert torch.allclose(apply_temperature(logits, 2.0), logits / 2.0)
    with pytest.raises(ValueError):
        apply_temperature(logits, 0.0)

    # Top-k keeps exactly k non-inf entries
    filtered_k = apply_top_k(logits, 2)
    assert torch.isfinite(filtered_k).sum().item() == 2
    assert torch.isfinite(filtered_k[0]) and torch.isfinite(filtered_k[1])

    # Top-p keeps valid prob mass summing to 1.0 and always keeps top-1 even for tiny p.
    filtered_tiny_p = apply_top_p(logits, 0.01)
    assert torch.isfinite(filtered_tiny_p[0])
    assert torch.isfinite(filtered_tiny_p).sum().item() == 1

    cfg = SamplingConfig(temperature=0.8, top_k=3, top_p=0.9)
    probs = compute_filtered_probs(logits, cfg)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert (probs >= 0.0).all()
    assert (probs > 0.0).sum().item() <= 3


def test_repetition_penalty_lowers_positive_and_negative_seen_logits() -> None:
    raw = torch.tensor([2.0, -2.0, 0.5, 1.0])
    penalized = apply_repetition_penalty(raw, [0, 1], penalty=2.0)
    # Does not mutate input
    assert raw[0].item() == pytest.approx(2.0)
    # Positive logit divided by 2, negative logit multiplied by 2 (both strictly lower!)
    assert penalized[0].item() == pytest.approx(1.0)
    assert penalized[1].item() == pytest.approx(-4.0)
    assert penalized[2].item() == pytest.approx(0.5)
    assert penalized[3].item() == pytest.approx(1.0)

    # With penalty=2.0, seen token 0 drops from 2.0 -> 1.0 so token 3 (1.5) wins greedy!
    logits2 = torch.tensor([2.0, 1.5, 0.1])
    assert sample_next_token(logits2, SamplingConfig(temperature=0.0, repetition_penalty=2.0), seen_token_ids=[0]) == 1

    with pytest.raises(RuntimeError, match="non-finite"):
        sample_next_token(torch.tensor([float("nan"), float("inf")]), SamplingConfig())


def test_utf8_stream_decoder_never_emits_garbled_replacement_mid_stream(tmp_path: Path) -> None:
    tok, _ = _tiny_tok_and_model(tmp_path)
    sample = "Hi 😀🚀 café résumé!"
    ids = tok.encode(sample, add_bos=False, add_eos=False)

    decoder = UTF8StreamDecoder(tok)
    chunks: list[str] = []
    for tid in ids:
        chunk = decoder.push(tid)
        assert "\ufffd" not in chunk, f"Garbled replacement char leaked mid-stream: {chunk!r}"
        if chunk:
            chunks.append(chunk)
    tail = decoder.flush()
    assert "".join(chunks) + tail == tok.decode(ids, skip_special_tokens=True)
    assert "😀" in "".join(chunks) + tail
    assert "café" in "".join(chunks) + tail


def test_generate_eos_stop_context_cap_and_stream_equivalence(tmp_path: Path) -> None:
    tok, model = _tiny_tok_and_model(tmp_path, max_seq_len=16)

    # Context cap enforcement on oversized prompt
    long_ids = resolve_prompt_ids("word " * 50, tok, max_seq_len=16)
    assert len(long_ids) == 16

    # Empty prompt seeds BOS
    assert resolve_prompt_ids("", tok, max_seq_len=16) == [tok.bos_token_id]

    # max_new_tokens=0 returns immediately
    zero_res = generate(model, tok, "Hello", SamplingConfig(max_new_tokens=0))
    assert zero_res.text == ""
    assert zero_res.generated_token_count == 0
    assert list(stream_generate(model, tok, "Hello", SamplingConfig(max_new_tokens=0))) == []

    # Greedy generate() and stream_generate() match identically and respect model.training.
    model.train()
    cfg = SamplingConfig(max_new_tokens=8, temperature=0.0, repetition_penalty=1.1, penalize_prompt=False)
    gen_res = generate(model, tok, "Hello world", cfg)
    streamed = "".join(stream_generate(model, tok, "Hello world", cfg))
    assert gen_res.text == streamed
    assert gen_res.generated_token_count <= 8
    assert model.training is True

    # Verify EOS stops immediately using a stub model that always predicts EOS token.
    class _AlwaysEOS(torch.nn.Module):
        def __init__(self, real_cfg: PIXIRConfig, eos_id: int) -> None:
            super().__init__()
            self.config = real_cfg
            self.eos_id = eos_id
            self.calls = 0

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            self.calls += 1
            logits = torch.full((x.size(0), x.size(1), self.config.vocab_size), -10.0)
            logits[:, :, self.eos_id] = 10.0
            return logits, None

    eos_stub = _AlwaysEOS(model.config, tok.eos_token_id)
    eos_res = generate(eos_stub, tok, "Hello", SamplingConfig(max_new_tokens=10, temperature=0.0))  # type: ignore[arg-type]
    assert eos_res.stopped_reason == "eos"
    assert eos_res.generated_token_count == 0
    assert eos_res.text == ""
    assert eos_stub.calls == 1
