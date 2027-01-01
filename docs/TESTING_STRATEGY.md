# PIXIR — Testing Strategy & Mandatory Test Matrix

> Enforces [RULES.md](../RULES.md) — **Rule 2: No code is done without passing required test cases.**

---

## 1. Core Testing Philosophy

1. **Test every layer as soon as it is written** (Hour 4 of every 5-hour day in [TRACKER.md](../TRACKER.md)).
2. **Mathematical invariants beat eyeballing.** A Transformer can train with a subtle causal-mask leak or broken RoPE and still print decreasing loss! Unit tests catch silent bugs immediately.
3. **Deterministic & offline by default.** Unit tests use fixed seeds (`seed=42`) and mocked HTTP/API responses so `pytest -m "not live"` runs fast anywhere.
4. **Regression-first bug fixing.** Every bug fix ships with a test that reproduces the failure before the fix and passes after.
5. **Never weaken a test to get green.** Update assertions only when requirements genuinely change — and append why in [DOCUMENTATION_LOG.md](DOCUMENTATION_LOG.md).

---

## 2. Planned Test Directory Layout

```text
tests/
├── conftest.py                 # Shared fixtures: tiny configs, seeds, dummy tokenizer, sample HTML
├── unit/
│   ├── test_config.py          # Phase 0: config loader, validation, seed helpers
│   ├── test_tokenizer.py       # Phase 1: BPE encode/decode, specials, UTF-8, padding
│   ├── test_params.py          # Phase 2: exact param count, tied weights, non-trainable RoPE
│   ├── test_rope.py            # Phase 2: shapes, norm preservation, relative-distance invariance
│   ├── test_attention.py       # Phase 2: scaling, causal mask no-future-leak, multi-head shapes
│   ├── test_ffn_block.py       # Phase 2: GELU FFN, Pre-LN, residuals, gradient flow
│   ├── test_model.py           # Phase 2: full forward, weight init, overfit-1-batch sanity
│   ├── test_dataset.py         # Phase 3: cleaning, dedup, packing=512, shift-by-1 labels
│   ├── test_checkpoint.py      # Phase 3: save/resume exact state & RNG restoration
│   ├── test_sft.py             # Phase 4: chat format, assistant-only -100 mask, zero split overlap
│   ├── test_sampling.py        # Phase 5: greedy, temp, top-k, top-p, repetition penalty, EOS stop
│   ├── test_kv_cache.py        # Phase 5: exact logit match vs no-cache, memory formula, overflow
│   ├── test_search_robots.py   # Phase 6: robots.txt rules, crawl-delay, rate limits
│   ├── test_search_extract.py  # Phase 6: HTML stripping, cleaning, dedup, quality filter
│   ├── test_search_rag.py      # Phase 6: chunking, BM25 ranking, <=512 token budget, URLs
│   ├── test_api_schemas.py     # Phase 7: request validation, error codes, SSE event format
│   └── test_optimizations.py   # Phase 9: SDPA equivalence, dtype/quantization tolerances
├── integration/
│   ├── test_hf_roundtrip.py    # Phase 3: export safetensors -> reload -> exact logits
│   ├── test_rag_pipeline.py    # Phase 6: fixture crawl -> index -> retrieve -> inject -> mock gen
│   └── test_api_server.py      # Phase 7: FastAPI /health, /chat, /chat/stream, /search, 429/503
└── smoke/                      # Marked @pytest.mark.live (opt-in post-deploy)
    └── test_live_deployment.py # Phase 10: chat.pixir.in DNS, TLS, streaming, rate limits
```

Frontend & Worker suites:
- `worker/test/` — Cloudflare Worker unit/contract tests (`vitest` or Node test runner).
- `web/__tests__/` — React/Next.js component, SSE stream parser, and XSS sanitization tests.

---

## 3. Mandatory Test Matrix by Phase

| Phase | Component | Required Test Cases (Minimum Bar) |
| :--- | :--- | :--- |
| **0** | Config / Seed / Utils | Valid YAML load; missing/invalid field raises error; identical RNG draws with same seed; Colab/Drive path helper works on Windows & Linux paths. |
| **1** | BPE Tokenizer | `vocab_size == 8192`; `BOS/EOS/PAD/UNK` exist & unique; `decode(encode(x))` round-trips normal ASCII & UTF-8; empty string handled; long string truncates cleanly; padding mask matches; save/reload produces identical IDs. |
| **2** | `PIXIR-4180K` Model | `tok_emb.weight is lm_head.weight`; parameter counter matches formula (no double-count, RoPE `requires_grad=False`); RoPE preserves L2 norm & depends on `m-n`; **causal future-leak test** (changing token `t+k` changes logits `0..t` by `0.0`); softmax rows sum to `1.0`; finite logits (no NaN/Inf); all trainable params receive non-zero grads; **overfit 1 batch** reduces loss sharply. |
| **3** | Pretraining & Export | Text cleaner deterministic; val/train split zero exact-dup overlap; sequence packer yields exact `[B, 512]` and target equals input shifted by 1; manual loss matches `F.cross_entropy`; save/resume checkpoint continues identical step & loss trajectory; HF `safetensors` reload logits match (`atol=1e-5`). |
| **4** | Instruction SFT | Zero leakage between pretraining val/eval & SFT dataset; chat template encodes/decodes cleanly; **prompt & pad positions masked to `-100`** so loss only averages assistant tokens; eval metrics (perplexity, accuracy, repetition rate) verified on synthetic fixtures. |
| **5** | Inference & KV Cache | Greedy output deterministic; `top_k=1` equals greedy; `top_p` keeps valid probability mass; stops immediately on `EOS`; **KV-cached logits match full recompute (`max_abs_diff < 1e-4` FP32)** across prefill + multi-step decode & `offset > 0`; cache byte size matches formula; >512 context triggers safe eviction/guard; streaming yields coherent chunk order. |
| **6** | `PIXIR Search` RAG | `robots.txt` allow/disallow & `Crawl-delay` respected; rate limiter blocks rapid duplicate host requests; timeout & bad status handled gracefully; HTML extractor drops `<script>`, `<style>`, `<nav>`, ads; cleaner removes duplicates; chunker honors max token size & overlap; BM25 ranks exact relevant doc highest; **context builder strictly ≤ 512 tokens** and keeps source URLs. |
| **7** | API & CF Worker | Invalid/empty/oversized prompts return `400/422`; `/health` returns version & model readiness; `/chat/stream` emits valid ordered SSE events ending with `done`; backend down returns friendly `503` (no raw stack traces); rate limit returns `429`; CORS restricted properly; Worker strips/injects auth cleanly with zero leaked keys. |
| **8** | `chat.pixir.in` UI | Message send/disable while streaming; Stop cancels stream cleanly; New chat resets history; Copy & Regenerate work; split SSE chunks reassemble properly; dropped network shows friendly retry banner; **malicious HTML/script inside Markdown is sanitized (XSS test)**; source URLs render with `rel="noopener noreferrer"`; mobile viewport overflow check. |
| **9** | Optimization Lab | `SDPA` output matches manual attention (`atol=1e-5` FP32 / documented tol FP16); INT8 quantized model loads, stays within documented perplexity budget, and preserves greedy sanity tests; benchmark script outputs reproducible JSON matching schema. |
| **10** | Launch Smoke | Live `/health`, direct chat, streaming chat, web-assisted cited query, rate-limit trigger, secret-scan clean (`git`), full offline regression green. |

---

## 4. Pytest Markers & Standard Commands

```bash
# Fast unit tests (run every Hour 4)
pytest tests/unit -q

# Unit + offline integration (run before every milestone/PR)
pytest -m "not live and not slow" -q

# Full suite including slow training sanity tests
pytest -m "not live" -q

# Opt-in live deployment smoke tests (Phase 10)
pytest -m live -q
```
