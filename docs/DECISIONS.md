# PIXIR — Architecture Decision Records (ADRs)

> Append new ADRs when major design choices change. Never delete old ADRs; mark superseded ones as `SUPERSEDED by ADR-XXX`.

---

### ADR-001: Build `PIXIR-4180K` From Scratch (No Pretrained Foundation)
- **Status:** Accepted (2027-01-01)
- **Context:** The primary goal of PIXIR is mastering modern LLM internals (tokenizer, RoPE, attention, training, KV caching, inference) rather than shipping a wrapper around an existing pretrained LLM.
- **Decision:** Implement a ~4.18M-parameter decoder-only Transformer from scratch in PyTorch. No pretrained LLM weights may serve as the base model.
- **Consequences:** Weak general-world knowledge initially — mitigated by narrow evaluation benchmarks and pairing with `PIXIR Search` (RAG).

### ADR-002: Pre-Norm Decoder-Only Transformer with RoPE, GELU & Tied Embeddings
- **Status:** Accepted (2027-01-01)
- **Context:** Need a compact, modern, clean architecture around ~4.18M params and 512 context window.
- **Decision:** 6 Pre-LayerNorm blocks, `d_model=192`, `n_heads=6` (`d_head=32`), provisional `d_ff=736` (to be verified/locked by `scripts/count_params.py`), RoPE on Q/K (0 extra params), GELU FFN, tied input/output embeddings (saves **1,572,864** parameters).
- **Consequences:** Clean educational implementation and tight parameter efficiency; manual attention implemented first, `SDPA` benchmarked later (Phase 9).

### ADR-003: Decouple `PIXIR Search` (RAG) From the 4.18M Model
- **Status:** Accepted (2027-01-01)
- **Context:** A 4.18M SLM cannot reliably store broad world facts or execute complex retrieval instructions.
- **Decision:** Build `PIXIR Search` as an independent crawler, cleaner, chunker, index, and query-processing/retrieval layer that injects budgeted passages (≤ 512 total tokens) and attaches source URLs.
- **Consequences:** Simpler, more reliable factual answers with verifiable citations; keeps the Transformer small and focused on generation.

### ADR-004: Zero-Cost Infrastructure First (Exclude Cloudflare R2 Initially)
- **Status:** Accepted (2027-01-01)
- **Context:** Initial budget target is \$0 without requiring payment card setup for object storage.
- **Decision:** Use GitHub (code/docs), Google Colab (GPU training), Google Drive (checkpoints/datasets), Hugging Face Hub (public model weights/tokenizer), Cloudflare Pages + Workers free tier (`chat.pixir.in`), separate inference host, and optional D1/Supabase. Exclude Cloudflare R2 initially.
- **Consequences:** Free-tier deployments carry rate limits and possible cold/sleep periods — documented honestly to users.

### ADR-005: Append-Only Living Documentation & Mandatory Test Cases
- **Status:** Accepted (2027-01-01)
- **Context:** Building from scratch over 48 days requires rock-solid correctness and preserved engineering memory of every decision, function, and fix.
- **Decision:** Every code/config change requires (1) a sequential **append-only** entry in [DOCUMENTATION_LOG.md](DOCUMENTATION_LOG.md) explaining what, why, and how it works, and (2) passing automated test cases per [TESTING_STRATEGY.md](TESTING_STRATEGY.md).
- **Consequences:** Slightly slower initial coding (Hour 4 tests + Hour 5 docs each day), dramatically fewer silent ML bugs and complete study documentation.

### ADR-006: Separate Pretraining and Instruction Fine-Tuning Datasets
- **Status:** Accepted (2027-01-01)
- **Context:** Mixing eval/instruction examples into pretraining inflates metrics and hides real generalization limits.
- **Decision:** Maintain separate corpora, manifests, and automated duplicate/overlap checks between Stage 1 pretraining, Stage 2 instruction SFT, and Stage 3 evaluation.
- **Consequences:** Honest, trustworthy evaluation numbers suitable for a public model card.


### ADR-007: Lock `d_ff = 744` with Linear+LN Biases and Tied Embeddings (`4,186,992` Params)
- **Status:** Accepted (2027-01-01)
- **Context:** `ADR-002` marked `d_ff=736` (`4,168,512` params) provisional until verified by `scripts/count_params.py` in Phase 2 · Day 6. Audited candidates: `d_ff=736` (`4,168,512`), `d_ff=741` (`4,180,062`), `d_ff=744` (`4,186,992`), and bias-free linear `d_ff=745` (`4,179,072`).
- **Decision:** Lock `d_ff = 744`, `use_bias = True`, `ln_bias = True`, `tie_embeddings = True` (`config_hash` prefix `4c68278a1604`). Exact total trainable parameters = **`4,186,992`** (`+6,992` vs 4.18M target).
- **Consequences:** Hardware-friendly multiple of 8 for tensor-core/GPU matmuls on Colab T4, preserves tied embeddings (saves **1,572,864** params), and leaves KV-cache memory unchanged (`2.25 MiB` @ 512 ctx, `FP16`, `B=1`). `ARCHITECTURE.md` will be updated during the Phase 2 audit (Day 11).


### ADR-008: Phase 9 Optimization Lock — Keep Manual Default, Adopt Opt-In `SDPA` & `FP16` KV Cache
- **Status:** Accepted (2027-01-01)
- **Context:** Phase 9 benchmarked `SDPA` vs `manual` attention, dynamic `torch.cat` vs pre-allocated `FP32`/`FP16`/`INT8` KV caches, and `Int8WeightOnlyLinear` against reproducible baselines on `PIXIR-4180K` (logged in `BENCHMARKS_LOG.md` & `RESEARCH_NOTES.md`).
- **Decision:**
  1. Keep `attn_backend="manual"` as the default (Rule 3 educational transparency), and expose opt-in **`attn_backend="sdpa"`** (`2.48×` faster CPU prefill @ `T=512`, `max_abs_diff = 1.07e-06`).
  2. Recommend **`FP16` KV cache** (`2.25 MiB`, `166.4 tok/s` CPU, `max_diff = 8.10e-05`, `-27.6%` T4 VRAM vs no-cache) when bounded memory matters; keep `FP32` default for exactness tests.
  3. Keep **`Int8KVCache`** (`1.266 MiB`, `85.7 tok/s`) and **`Int8WeightOnlyLinear`** (`8.58 MiB`, `-46.3%`, `100.1 tok/s`) isolated as **experimental** flags until backed by fused INT8 kernels.
- **Consequences:** Zero risk to existing baseline tests; adopters gain verified `SDPA` prefill and `FP16` KV memory wins without degrading quality or hiding manual Transformer internals.