# PIXIR — Master Engineering Plan (`v1.0`)

> **Goal:** Build, train, evaluate, optimize, document, test, and deploy `PIXIR-4180K` and the `chat.pixir.in` platform from scratch in **48 Days × 5 Hours/Day (240 Hours)** at zero/minimal cost.
> **Paired Documents:** [ARCHITECTURE.md](ARCHITECTURE.md) · [RULES.md](RULES.md) · [TRACKER.md](TRACKER.md) · [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md)

![PIXIR Build Roadmap Timeline](docs/images/pixir-roadmap-timeline.jpg)

---

## 1. Major Milestones

| Milestone | Target | Exit Criteria (Measurable) |
| :--- | :--- | :--- |
| **M1 — Model & HF Reload** | End of Phase 3 (Day 17, 85h) | `PIXIR-4180K` pretrained from scratch, generates meaningful text, exported as `model.safetensors` + tokenizer to public Hugging Face repo, reloaded cleanly in a fresh environment with matching logits. |
| **M2 — Instruct & KV Engine** | End of Phase 5 (Day 26, 130h) | Instruction fine-tuned `v0.2` evaluated on narrow tasks (grammar, rewrite, QA); KV-cached streaming engine matches non-cached logits exactly and has baseline latency/memory benchmarks logged. |
| **M3 — Full Platform Preview** | End of Phase 8 (Day 41, 205h) | `PIXIR Search` (polite crawler + RAG) connected through FastAPI + Cloudflare Worker to `chat.pixir.in` Pages preview with streaming, history, copy/regenerate, and clickable source URLs. |
| **M4 — Public Beta Launch** | End of Phase 10 (Day 48, 240h) | Phase 9 optimizations benchmarked vs baseline; `chat.pixir.in` live on Cloudflare DNS with rate limits, monitoring, security checks, finalized HF model card, and green smoke test suite (`v1.0`). |

---

## 2. Phase-by-Phase Execution Plan (Phases 0–10)

### Phase 0 — Foundation & Environment (Days 1–2 · 10 Hours)
- **Objective:** Prepare accounts, repo structure, Python environment, config schema, license, Colab/Drive bridge, and test runner before writing model code.
- **Deliverables:** `configs/model_4180k.yaml`, `requirements.txt`, `pyproject.toml`, `LICENSE`, `src/pixir/utils/{config.py,seed.py,logging.py}`, `notebooks/00_env_check.ipynb`, `.env.example`, passing `pytest` baseline.
- **Key Tests:** Config loader validation, invalid field rejection, deterministic seed check, environment import & Drive path helper tests.
- **Exit Gate:** Fresh venv + Colab notebook both pass `pytest -q` and commit cleanly to GitHub.

### Phase 1 — BPE Tokenizer (Days 3–5 · 15 Hours)
- **Objective:** Train and wrap an independent 8,192-vocab UTF-8 BPE tokenizer (`BOS`, `EOS`, `PAD`, `UNK`).
- **Deliverables:** `src/pixir/tokenizer/{train_bpe.py,pixir_tokenizer.py}`, corpus prep script, `scripts/analyze_tokens.py`, exported `tokenizer.json` + `tokenizer_config.json`.
- **Investigations:** Text normalization, vocab construction, subword merges, encoding/decoding, `UNK` handling, token-per-word efficiency on English & grammar samples.
- **Key Tests:** Round-trip decode fidelity, exact special token IDs, vocab size = `8,192`, empty/long/emoji/UTF-8 edge cases, truncation & padding masks, save/reload equivalence.
- **Exit Gate:** Tokenizer trained, analyzed, reloaded identically from disk, and logged in `docs/DOCUMENTATION_LOG.md`.

### Phase 2 — Transformer Architecture `PIXIR-4180K` (Days 6–11 · 30 Hours)
- **Objective:** Implement every Decoder-Only Transformer primitive from scratch in basic PyTorch ops, verify exact parameter count (~4.18M target), and confirm learning dynamics.
- **Deliverables:**
  - `src/pixir/model/config.py` (`PIXIRConfig`)
  - `src/pixir/model/rope.py` (precomputed cos/sin + pair rotation with position `offset`)
  - `src/pixir/model/attention.py` (manual causal multi-head self-attention, optional `past_kv` hook)
  - `src/pixir/model/ffn.py` (`192 → d_ff → 192` with GELU)
  - `src/pixir/model/block.py` (Pre-LayerNorm + residual connections)
  - `src/pixir/model/transformer.py` (`PIXIRModel` with tied embeddings & weight init)
  - `scripts/count_params.py` (exact param audit without double-counting tied weights)
- **Key Tests:** Exact param count (matches formula & locks `d_ff`), tied weight pointer identity (`is`), RoPE L2-norm preservation & relative-distance invariance, **strict causal mask future-leak test**, softmax sum-to-1, gradient flow to every trainable param, NaN/Inf guard, **overfit-a-single-batch loss drop test** (loss → near 0).
- **Exit Gate:** Locked config near 4.18M params, all Phase 2 unit/math tests green, parameter breakdown logged in `docs/BENCHMARKS_LOG.md`.

### Phase 3 — Pretraining Pipeline & Foundation Training (Days 12–17 · 30 Hours)
- **Objective:** Build an end-to-end causal LM training pipeline, train `PIXIR-4180K` Stage 1 on Colab GPU with Drive checkpointing, evaluate, and hit **Milestone 1** (Hugging Face upload + reload).
- **Deliverables:**
  - `src/pixir/training/{data_clean.py,dataset.py,packer.py,train_pretrain.py,checkpoint.py,eval.py}`
  - `notebooks/01_pretrain_colab.ipynb`
  - `scripts/export_hf.py` (`model.safetensors` + JSON configs + model card)
  - Public HF repo `Sudhanshuu/pixir-4180k` (`v0.1-base`)
- **Dataset Policy:** Licensed open English corpus recorded in `docs/DATA_AND_CRAWLER_POLICY.md`; strict deduplication and separate held-out validation split.
- **Key Tests:** Cleaning/dedup determinism, sequence packer exact length `512` & no cross-split leakage, shift-by-1 label alignment, loss calculation matches `F.cross_entropy`, checkpoint save/resume restores optimizer/step/RNG identically, HF export/reload produces identical logits (`atol=1e-5`).
- **Exit Gate (M1):** First meaningful generated continuations recorded, validation perplexity logged, model reloaded cleanly from Hugging Face Hub.

### Phase 4 — Instruction Fine-Tuning & Evaluation (Days 18–21 · 20 Hours)
- **Objective:** Fine-tune Stage 1 weights on a strictly separate curated instruction dataset covering grammar correction, sentence restructuring, drafting, rewriting, simple explanations, and basic QA.
- **Deliverables:** `data/README.md` (source manifests), `src/pixir/training/{chat_format.py,sft_dataset.py,train_sft.py,task_eval.py}`, `notebooks/02_sft_colab.ipynb`, HF release tag `v0.2-instruct`.
- **Key Tests:** Zero overlap check between pretraining val/eval and SFT sets, prompt template round-trip, **assistant-only loss mask test** (`-100` on prompt/pad tokens), learning-rate schedule & early stopping check, task accuracy / repetition-rate metric calculator tests.
- **Exit Gate:** Side-by-side base vs SFT results, repetition rate, perplexity, and honest failure-mode catalog logged in `docs/BENCHMARKS_LOG.md`.

### Phase 5 — Inference Engine & KV Caching (Days 22–26 · 25 Hours)
- **Objective:** Build a streaming autoregressive inference engine, implement KV caching from scratch, verify mathematical equivalence against non-cached baseline, and benchmark latency & memory.
- **Deliverables:**
  - `src/pixir/inference/{sampling.py,kv_cache.py,generator.py,benchmark.py,cli.py}`
  - Support for greedy, temperature, top-k, top-p, repetition penalty, EOS stop, max-tokens guard, token streaming iterator.
  - KV-cache eviction / sliding-window overflow guard for contexts > 512 tokens.
- **Key Tests:** Deterministic greedy decoding, top-k/top-p probability invariants, EOS stops immediately, **exact logit equivalence (`max_abs_diff < 1e-4` FP32)** between KV-cached decode and full recompute across multi-step prompts & batch sizes, cache memory formula check, overflow handling, streaming chunk order.
- **Exit Gate (M2):** Baseline vs KV-cached metrics (`TTFT`, `tok/s`, `prefill`, `decode`, `cache RAM`, `peak RAM`) logged in `docs/BENCHMARKS_LOG.md`.

### Phase 6 — `PIXIR Search`: Custom Web Crawler & RAG (Days 27–32 · 30 Hours)
- **Objective:** Build an independent web-crawling, extraction, indexing, and retrieval engine so `PIXIR-4180K` answers questions using grounded external passages with citations.
- **Deliverables:**
  - `src/pixir/search/{discovery.py,robots.py,crawler.py,extractor.py,cleaner.py,chunker.py,index.py,retriever.py,context_builder.py}`
  - Separate query-processing layer (does not rely on the 4.18M model to formulate complex search syntax).
  - Lightweight BM25/inverted index baseline (+ feasibility note/experiment for optional lightweight embedding model).
- **Key Tests:** `robots.txt` allow/disallow & crawl-delay compliance, per-domain rate limit & timeout enforcement, URL normalization & dedup, HTML boilerplate stripping, low-quality filter, chunk size/overlap & sentence boundary checks, BM25 ranking sanity tests, **context builder never exceeds 512 tokens** and preserves source URLs.
- **Exit Gate:** End-to-end offline RAG fixture test retrieves expected passage, formats prompt ≤ 512 tokens, and emits source URLs.

### Phase 7 — `PIXIR API` & Request Router (Days 33–36 · 20 Hours)
- **Objective:** Expose `PIXIR Core` and `PIXIR Search` through a clean FastAPI service and route public traffic via Cloudflare Workers (with optional D1/Supabase metadata).
- **Draft API Contract:**
  - `GET /health` → service status, loaded model version, context limit, ready flag
  - `POST /chat` → non-streaming JSON reply + optional `sources[]` + token/timing metadata
  - `POST /chat/stream` → SSE token stream (`token`, `sources`, `done`, `error` events)
  - `POST /search` → standalone retrieval debug endpoint (rate-limited / gated)
  - `GET /metrics` → safe aggregate telemetry (no prompts/PII)
- **Deliverables:** `src/pixir/api/{app.py,schemas.py,rag_service.py}`, `worker/{wrangler.toml,src/index.ts,test/}`, optional `db/schema.sql` (D1/Supabase).
- **Key Tests:** Schema validation (reject empty/oversized prompts), SSE event ordering, timeout/backend-offline graceful 503 response, CORS headers, rate limiter triggers `429`, Worker proxy contract tests, no leaked secrets/tracebacks.
- **Exit Gate:** Worker proxy cleanly serves `/health`, `/chat`, and `/chat/stream` against local mocked & live inference host.

### Phase 8 — `PIXIR Chat` Frontend (`chat.pixir.in`) (Days 37–41 · 25 Hours)
- **Objective:** Build a clean, fast, accessible conversational web UI hosted on Cloudflare Pages (no unfinished features exposed).
- **v1 Features:** Text input, Send button, SSE streaming responses, Stop button, conversation history, New conversation, Copy response, Regenerate response, Web-Assisted toggle, collapsible Source References with clickable URLs, clear model-limitation & free-tier status banner.
- **Deferred (Post-v1):** User accounts, multi-device sync, model selector, custom system instructions, feedback DB.
- **Deliverables:** `web/` React/Next.js app, design tokens, API client, sanitized Markdown renderer, Cloudflare Pages preview deployment.
- **Key Tests:** Component tests (input, send, disable while streaming, copy, regenerate, new chat), SSE parser handles split chunks & dropped connections, XSS sanitization test on malicious Markdown/HTML, source URL rendering safety (`rel="noopener noreferrer"`), keyboard navigation & mobile viewport checks.
- **Exit Gate (M3):** Working end-to-end preview URL handling direct chat, grammar fix, and web-assisted cited answers.

### Phase 9 — Optimization & Research Benchmarks (Days 42–45 · 20 Hours)
- **Objective:** Experiment rigorously against reproducible baselines across attention, KV caching, quantization, and context/tokenizer studies.
- **Deliverables:**
  - `F.scaled_dot_product_attention` backend flag + equivalence/speed benchmark vs manual attention
  - KV cache layout & dtype (`FP32` vs `FP16`/`BF16` vs `INT8`) memory/throughput experiments
  - Dynamic INT8 / weight-only quantization study (size, perplexity drop, tok/s)
  - Research brief documenting findings on context extension, tokenizer efficiency, speculative decoding, and distillation (clearly marked as future experiments, not v1 promises).
- **Key Tests:** Numerical equivalence vs FP32 baseline within documented tolerances, regression guard ensuring optimization flags don't break default path, reproducible benchmark harness CLI tests.
- **Exit Gate:** Full comparison tables appended to `docs/BENCHMARKS_LOG.md`; adopt only optimizations that pass quality & speed gates.

### Phase 10 — Public Launch & Hardening (Days 46–48 · 15 Hours)
- **Objective:** Deploy `chat.pixir.in` publicly on Cloudflare free tier, finalize Hugging Face model card, complete security & smoke tests, and publish `v1.0`.
- **Deliverables:** DNS & TLS for `pixir.in` / `chat.pixir.in`, production Worker config, rate limits, health probe/uptime notes, finalized `README.md` + HF `pixir-4180k` model card, `v1.0` Git tag & release notes.
- **Key Tests:** Live smoke tests (`/health`, direct chat, streaming, RAG citation, rate-limit `429`, offline fallback message), secret-scan across git history, license & dataset audit, full regression run (`pytest` + Worker + Web).
- **Exit Gate (M4):** Public beta live, honest free-tier limitations visible, zero critical defects, all docs & `TRACKER.md` up to date.

---

## 3. Risk Register & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Colab runtime disconnects mid-training | Lost GPU hours | Checkpoint model + optimizer + step + RNG to Google Drive every N steps; test resume drill on Day 15. |
| 4.18M model hallucinates or lacks general facts | Poor user trust | Scope benchmark to narrow tasks (grammar, rewrite, simple QA); offload factual lookup to `PIXIR Search` RAG; state limitations honestly in UI & model card. |
| Context window (512) fills up with RAG snippets | Truncated prompts/answers | Strict token-budgeted `context_builder.py` reserves fixed room for prompt + reply; summarize/trim chunks cleanly. |
| Free-tier inference host sleeps or hits quota | Downtime on `chat.pixir.in` | Graceful `503` + friendly UI banner ("experimental free-tier inference currently resting"); zero fake uptime promises. |
| Scope creep (accounts, R2, huge model) | Never ships v1 | Enforced by [RULES.md](RULES.md): no R2 initially, defer accounts/multi-model selector until post-v1, follow 48-day plan sequentially. |
| Silent bugs in RoPE, mask, or KV cache | Garbage loss / wrong outputs | Mandatory tests (Rule 2): future-leak mask test, overfit-1-batch test, exact KV-cache logit equivalence test. |
| Docs drift from code | Lost learning value | Mandatory append-only entry in [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) every Hour 5 (Rule 1). |

---

## 4. Future Research Roadmap (Post-v1.0 Experiments)

Tracked separately from v1 commitments (each requires a baseline comparison):
1. **KV-cache optimization** — paged/block cache, quantized KV, cache eviction policies
2. **Attention optimization** — Flash/SDPA fusion, GQA/MQA experiments
3. **Quantization** — INT8 / INT4 QAT or weight-only kernels
4. **Context extension** — RoPE frequency scaling / YaRN + longer-context fine-tuning
5. **Tokenizer optimization** — domain-aware BPE vocab tuning & fertility benchmarks
6. **Speculative decoding** — tiny draft/verify study
7. **Model distillation** — distilling stronger open teacher logits (separate experimental branch, never altering scratch-built `PIXIR-4180K` claim)
8. **Efficient training** — gradient accumulation, mixed precision, curriculum packing
9. **Retrieval optimization** — hybrid BM25 + lightweight dense embeddings, reranking
