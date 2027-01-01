"""Offline end-to-end RAG integration test for Phase 6 Day 32 (<= 512 tokens + citations)."""

from __future__ import annotations

from pathlib import Path

import torch

from pixir.inference.engine import PIXIREngine
from pixir.inference.sampling import SamplingConfig
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.search.chunker import chunk_document
from pixir.search.cleaner import clean_extracted_text
from pixir.search.context_builder import ContextBudgetConfig, build_rag_context
from pixir.search.extractor import extract_html
from pixir.search.index import BM25Index
from pixir.search.retriever import RetrievalConfig, Retriever
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)

SOLAR_HTML = """<html><head><title>Solar Energy Guide</title><script>bad()</script></head>
<body><nav>Home | About</nav><main><article>
<p>Photovoltaic solar panels convert sunlight directly into electrical energy using silicon semiconductors.</p>
<p>When sunlight strikes a solar cell, photons knock electrons free to generate direct current electricity.</p>
<p>Accept all cookies to view ads.</p>
</article></main><footer>All rights reserved.</footer></body></html>"""

OCEAN_HTML = """<html><head><title>Ocean Currents Guide</title></head>
<body><main><article>
<p>Deep ocean currents transport warm tropical water toward the poles and cold polar water toward the equator.</p>
<p>Wind patterns, Earth rotation, and water salinity drive global ocean circulation across every basin.</p>
</article></main></body></html>"""


def test_offline_rag_pipeline_strict_512_budget_sources_and_fallback(tmp_path: Path) -> None:
    # 1. Build tiny tokenizer & model strictly offline
    corpus = [
        SOLAR_HTML,
        OCEAN_HTML,
        "Context: Question: Answer concisely using the context below.",
        "User: Assistant: solar panels sunlight electricity ocean currents.",
    ] * 10
    bpe_cfg = BPETrainConfig(vocab_size=320, min_frequency=1, show_progress=False)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)

    torch.manual_seed(42)
    model_cfg = PIXIRConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=512,
        dropout=0.0,
    )
    engine = PIXIREngine(PIXIRModel.from_config(model_cfg), tok, device="cpu", version_tag="rag-test")

    # 2. Extract -> Clean -> Chunk -> Index fixture HTML pages
    index = BM25Index()
    for url, raw_html in (
        ("https://example.org/solar", SOLAR_HTML),
        ("https://example.org/ocean", OCEAN_HTML),
    ):
        extracted = extract_html(raw_html, url=url)
        cleaned = clean_extracted_text(extracted.text)
        assert cleaned.passed_quality is True
        chunks = chunk_document(
            cleaned.text,
            url=url,
            title=extracted.title,
            token_counter=lambda s: len(tok.encode(s, truncate=False)),
            max_tokens=100,
            overlap_tokens=15,
        )
        assert all(c.token_count <= 100 for c in chunks)
        index.upsert(chunks)

    retriever = Retriever(index, RetrievalConfig(top_k=2, min_score=0.2, max_per_url=1))
    passages = retriever.retrieve("How do photovoltaic solar panels turn sunlight into energy?")
    assert len(passages) >= 1
    assert passages[0].chunk.url == "https://example.org/solar"

    # 3. Context builder strictly honors 512-token cap WITH reply headroom!
    budget_cfg = ContextBudgetConfig(max_context_tokens=512, reply_headroom_tokens=96)
    built = build_rag_context(
        "How do photovoltaic solar panels turn sunlight into energy?",
        passages,
        tok,
        budget_cfg,
    )
    assert built.used_rag is True
    assert built.prompt_tokens + 96 <= 512
    assert built.sources[0]["url"] == "https://example.org/solar"
    assert built.sources[0]["title"] == "Solar Energy Guide"
    assert "bad()" not in built.prompt
    assert "Accept all cookies" not in built.prompt

    # 4. Run end-to-end generation through PIXIREngine cleanly (raw pre-formatted prompt).
    res = engine.generate(built.prompt, SamplingConfig(max_new_tokens=16, temperature=0.0))
    assert isinstance(res.text, str)
    assert res.prompt_token_count + res.generated_token_count <= 512

    # 5. Graceful non-RAG fallback when zero relevant chunks exist.
    miss = retriever.retrieve("quantum banana telescope recipes")
    fallback = build_rag_context("quantum banana telescope recipes", miss, tok, budget_cfg)
    assert fallback.used_rag is False
    assert fallback.sources == ()
    assert fallback.prompt_tokens <= 512
