"""Integration tests for Phase 7 Day 34 API RAG service, gating, /metrics privacy, and timeouts."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from pixir.api.app import APIConfig, create_app
from pixir.api.rag_service import RAGService
from pixir.inference.generator import GenerationResult
from pixir.search.chunker import chunk_document
from pixir.search.index import BM25Index
from pixir.search.retriever import RetrievalConfig, Retriever
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


class _RecordingEngine:
    def __init__(self, *, slow: bool = False) -> None:
        self.slow = slow
        self.last_prompt = ""
        self.last_stats = {"ttft_ms": 5.0}

    def health_info(self) -> dict[str, object]:
        return {"ready": True, "model_name": "pixir-4180k", "version": "v0.2-instruct", "context_length": 512}

    def generate(self, prompt: str, cfg: object, **_kwargs: object) -> GenerationResult:
        self.last_prompt = prompt
        return GenerationResult("Solar cells convert sunlight.", (1, 2), 12, 2, "eos", 10.0)

    def stream_generate(self, prompt: str, cfg: object, **_kwargs: object):
        self.last_prompt = prompt
        if self.slow:
            time.sleep(0.08)
            yield "too "
            time.sleep(0.08)
            yield "late"
            return
        yield "Solar "
        yield "answer."


def _build_rag_service(tmp_path: Path) -> RAGService:
    corpus = ["Solar panels turn sunlight into electricity using silicon cells."] * 12
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1, show_progress=False)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)

    idx = BM25Index()
    chunks = chunk_document(
        "Solar panels turn sunlight into electricity using silicon cells.",
        url="https://example.org/solar",
        title="Solar Basics",
        token_counter=lambda s: len(tok.encode(s, truncate=False)),
        max_tokens=80,
    )
    idx.upsert(chunks)
    retriever = Retriever(idx, RetrievalConfig(top_k=2, min_score=0.2))
    return RAGService(retriever, tok)


def test_api_rag_sources_search_gating_and_metrics_privacy(tmp_path: Path) -> None:
    rag = _build_rag_service(tmp_path)
    eng = _RecordingEngine()
    secret_prompt = "PRIVATE_USER_PHRASE_DO_NOT_LOG_98765 How do solar panels make electricity?"

    # /search disabled by default (403)
    default_client = TestClient(create_app(engine=eng, rag_service=rag))
    assert default_client.post("/search", json={"query": "solar panels"}).status_code == 403

    # With /search explicitly enabled
    client = TestClient(
        create_app(engine=eng, rag_service=rag, cfg=APIConfig(enable_search_endpoint=True))
    )
    assert client.get("/health").json()["rag_available"] is True

    sr = client.post("/search", json={"query": "solar panels electricity", "top_k": 2})
    assert sr.status_code == 200
    assert sr.json()["sources"][0]["url"] == "https://example.org/solar"

    cr = client.post("/chat", json={"prompt": secret_prompt, "web_search": True})
    assert cr.status_code == 200
    body = cr.json()
    assert body["used_rag"] is True
    assert body["sources"][0]["url"] == "https://example.org/solar"
    assert "Solar Basics" in eng.last_prompt

    # /metrics must expose ONLY aggregate numbers (zero prompt text or PII!)
    mr = client.get("/metrics")
    assert mr.status_code == 200
    m = mr.json()
    assert m["chat_requests_total"] == 1
    assert m["search_requests_total"] == 1
    assert m["rag_hits_total"] == 1
    assert m["active_streams"] == 0
    assert "PRIVATE_USER_PHRASE_DO_NOT_LOG_98765" not in mr.text


def test_api_stream_timeout_emits_clean_error_event(tmp_path: Path) -> None:
    rag = _build_rag_service(tmp_path)
    eng = _RecordingEngine(slow=True)
    client = TestClient(create_app(engine=eng, rag_service=rag, cfg=APIConfig(request_timeout_s=0.02)))
    resp = client.post("/chat/stream", json={"prompt": "Explain solar panels", "web_search": True})
    assert resp.status_code == 200
    events = [
        (b.splitlines()[0][7:], json.loads(b.splitlines()[1][6:]))
        for b in resp.text.strip().split("\n\n")
        if len(b.splitlines()) >= 2
    ]
    assert events[0][0] == "sources"
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "timeout"
