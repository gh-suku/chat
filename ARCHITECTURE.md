# PIXIR — System & Model Architecture Blueprint

> Technical blueprint derived from [Context.txt](Context.txt) (`v0.1`) and expanded from the original reference diagram [sml archi.jpg](sml%20archi.jpg). All parameter counts and KV-cache numbers below were verified arithmetically via Python.

---

## 1. Overall Platform Architecture

![PIXIR Overall Platform Architecture](docs/images/pixir-system-architecture.jpg)

PIXIR is divided into four decoupled components so the small 4.18M conversational model focuses strictly on language understanding and generation while external services handle crawling, indexing, routing, and user interaction.

| Component | Name | Responsibility | Runtime / Host |
| :--- | :--- | :--- | :--- |
| **A** | **PIXIR Core** | `PIXIR-4180K` decoder-only Transformer, BPE tokenizer, KV cache, sampling engine | Separate PyTorch inference host (Colab/free-tier runner) |
| **B** | **PIXIR Search** | URL discovery, `robots.txt`-aware crawler, extraction, cleaning, chunking, indexing, retrieval & query processing | Independent Python service / index (BM25 + optional Vectorize/lightweight embeddings) |
| **C** | **PIXIR API** | Request router, validation, mode selection (direct vs RAG), context budgeting, SSE proxy, rate limiting | Cloudflare Workers (`chat.pixir.in/api/*`) + Python FastAPI backend |
| **D** | **PIXIR Chat** | Public web UI: messaging, SSE streaming, history, copy/regenerate, web-assisted toggle, source URLs | React / Next.js on Cloudflare Pages (`chat.pixir.in`) |

**Request Flow:**
1. User sends a message (optionally toggling **Web-Assisted Search**) from `chat.pixir.in`.
2. **Cloudflare Worker** validates input, enforces rate limits, and routes the request to the inference backend.
3. If **Web-Assisted** is enabled, **PIXIR Search** runs its own query-processing layer, retrieves top ranked passages, and trims them to fit strictly within the remaining **512-token context budget**.
4. **Context Assembly** packs `system/task prefix + conversation history + retrieved passages + user prompt` (≤ 512 tokens).
5. **PIXIR Core** prefills the prompt, decodes tokens autoregressively using the **KV Cache**, and streams tokens via SSE back through the Worker to the browser along with source URLs.

---

## 2. `PIXIR-4180K` Model Architecture

![PIXIR-4180K Decoder-Only Transformer Architecture](docs/images/pixir-4180k-transformer-architecture.jpg)

> Original inspiration reference kept intact: [sml archi.jpg](sml%20archi.jpg). Our upgraded diagram above removes external brand logos, adds **RoPE inside Q/K projections**, adds **tied input/output embeddings**, and annotates the exact `PIXIR-4180K` dimensions.

### 2.1 Hyperparameter Specification (Provisional)

| Parameter | Provisional Value | Notes |
| :--- | :--- | :--- |
| Architecture | Decoder-only Transformer | GPT-family inspired, Pre-LayerNorm |
| Target parameter count | ~4.18 million | Tuned & locked in Phase 2 (`scripts/count_params.py`) |
| Vocabulary size (`V`) | `8,192` | Custom BPE (`BOS`, `EOS`, `PAD`, `UNK`) |
| Embedding / model dim (`d_model`) | `192` | Shared across all residual streams |
| Transformer blocks (`n_layers`) | `6` | Stacked identically |
| Attention heads (`n_heads`) | `6` | `d_head = d_model / n_heads = 32` |
| Head dimension (`d_head`) | `32` | Even dimension required for RoPE pair rotation |
| Feed-forward dim (`d_ff`) | `736` (provisional) | See verified parameter audit in §2.2 |
| Context window (`max_seq_len`) | `512` tokens | Fixed initial window |
| Positional encoding | RoPE | Applied to `Q` and `K` only; **0 trainable params** |
| Normalization | LayerNorm (Pre-Norm) | Before Attention, before FFN, plus final `ln_f` |
| Activation | GELU | Inside 2-layer FFN (`d_model → d_ff → d_model`) |
| Embedding strategy | Tied input / output | `lm_head.weight` shares storage with `tok_emb.weight` |
| Objective | Causal LM | Cross-entropy over next-token logits |
| Framework | PyTorch | Manual ops first; `SDPA` benchmarked in Phase 9 |

### 2.2 Verified Exact Parameter Count Audit

Because [Context.txt](Context.txt) flags these hyperparameters as provisional, the exact parameter counts across bias and `d_ff` options are pre-verified below:

| Variant | Embeddings (tied) | Attn / block | FFN / block | 2×LN / block | All 6 Blocks | Final LN | **Total Trainable** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d_ff=736`, Linear bias=True, LN bias=True *(provisional)* | 1,572,864 | 148,224 | 283,552 | 768 | 2,595,264 | 384 | **4,168,512** (-11.5K) |
| `d_ff=736`, Linear bias=False, LN bias=True | 1,572,864 | 147,456 | 282,624 | 768 | 2,585,088 | 384 | **4,158,336** (-21.7K) |
| `d_ff=736`, No bias anywhere | 1,572,864 | 147,456 | 282,624 | 384 | 2,582,784 | 192 | **4,155,840** (-24.2K) |
| `d_ff=741`, Linear bias=True, LN bias=True | 1,572,864 | 148,224 | 285,477 | 768 | 2,606,814 | 384 | **4,180,062** (~exact) |
| `d_ff=744`, Linear bias=True, LN bias=True *(mult of 8)* | 1,572,864 | 148,224 | 286,632 | 768 | 2,613,744 | 384 | **4,186,992** (GPU-friendly) |
| `d_ff=745`, Linear bias=False, LN bias=True | 1,572,864 | 147,456 | 286,080 | 768 | 2,605,824 | 384 | **4,179,072** (~exact) |
| `d_ff=752`, Linear bias=False, LN bias=True *(mult of 16)* | 1,572,864 | 147,456 | 288,768 | 768 | 2,621,952 | 384 | **4,195,200** (tensor-core neat) |
| *Comparison: Untied `d_ff=736`, bias=True* | 1,572,864 | 148,224 | 283,552 | 768 | 2,595,264 | 384 | **5,741,376** (+1.57M) |

> **Decision checkpoint (Phase 2, Day 6):** `scripts/count_params.py` will run against the live PyTorch `PIXIRModel` and lock whether we keep `d_ff=736` (`4,168,512`), bump to `d_ff=741` (`4,180,062`), or choose hardware-aligned `d_ff=744` (`4,186,992`). Note: **Tying embeddings saves 1,572,864 parameters (~27.4% of an untied model!)** — critical for a small model.

---

## 3. RoPE & Masked Multi-Head Self-Attention Internals

![PIXIR-4180K RoPE and Masked Multi-Head Self-Attention Internals](docs/images/pixir-rope-causal-attention.jpg)

### 3.1 Tensor Shape Trace (Single Forward Pass)

Assume batch size `B`, sequence length `T ≤ 512`:

| Step | Operation | Output Shape | Key Detail |
| :--- | :--- | :--- | :--- |
| 1 | Token IDs input | `[B, T]` (`torch.long`) | IDs in `[0, 8191]` |
| 2 | Token Embedding lookup | `[B, T, 192]` | No additive positional embedding |
| 3 | Block `ln1` (Pre-LayerNorm) | `[B, T, 192]` | Normalizes over last dim (`192`) |
| 4 | Linear `Wq`, `Wk`, `Wv` | `[B, T, 192]` each | Split into `6` heads of `32` |
| 5 | Reshape & transpose | `[B, 6, T, 32]` each | `(B, T, 6, 32) → (B, 6, T, 32)` |
| 6 | Apply **RoPE** to `Q` and `K` | `[B, 6, T, 32]` | Positions `offset .. offset + T - 1` (supports KV cache!) |
| 7 | Scaled dot-product `Q @ K^T / √32` | `[B, 6, T, T_kv]` | `T_kv = T` (prefill) or `past + 1` (decode) |
| 8 | Add lower-triangular causal mask | `[B, 6, T, T_kv]` | Future positions set to `-∞` |
| 9 | `softmax(dim=-1)` | `[B, 6, T, T_kv]` | Rows sum to `1.0` |
| 10 | Multiply by `V` (`attn @ V`) | `[B, 6, T, 32]` | Weighted sum of value vectors |
| 11 | Transpose & concat heads | `[B, T, 192]` | `(B, 6, T, 32) → (B, T, 192)` |
| 12 | Output projection `Wo` + Residual add | `[B, T, 192]` | `x = x + attn_out` |
| 13 | Block `ln2` → `fc1` → `GELU` → `fc2` + Residual | `[B, T, 192]` | `192 → d_ff → 192`; `x = x + ffn_out` |
| 14 | Repeat steps 3–13 for 6 blocks | `[B, T, 192]` | Final `ln_f` applied after Block 6 |
| 15 | Tied LM Head (`F.linear(x, tok_emb.weight)`) | `[B, T, 8192]` | Unnormalized vocabulary logits |

### 3.2 RoPE Formula

For each head vector split into 2D pairs $(x_{2i}, x_{2i+1})$ at token position $m$, with base $\theta = 10000$ and inverse frequencies $\omega_i = \theta^{-2i / d_{\text{head}}}$ ($d_{\text{head}} = 32$, so $i \in \{0, \dots, 15\}$):

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\omega_i) & -\sin(m\omega_i) \\ \sin(m\omega_i) & \cos(m\omega_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

Properties verified by unit tests:
- Preserves vector L2 norm: $\|\text{RoPE}(x, m)\|_2 = \|x\|_2$.
- Dot product depends only on relative distance: $\langle \text{RoPE}(q, m), \text{RoPE}(k, n) \rangle = f(q, k, m - n)$.
- Zero trainable parameters (`cos` and `sin` stored as non-persistent or registered buffers).

---

## 4. Tokenization & Training Pipeline

![PIXIR-4180K Tokenizer, 3-Stage Training and Evaluation Pipeline](docs/images/pixir-training-pipeline.jpg)

- **Tokenizer (Independent Module):** Byte Pair Encoding (BPE) built with Hugging Face `tokenizers`, UTF-8 input, `vocab_size = 8,192`, special tokens `BOS`, `EOS`, `PAD`, `UNK`. Exported as `tokenizer.json` + `tokenizer_config.json`.
- **Stage 1 — Language Pretraining:** Packed 512-token sequences, shift-by-1 causal LM labels, cross-entropy loss, AdamW + warmup/cosine LR schedule, gradient clipping, periodic checkpoint saves to Google Drive.
- **Stage 2 — Instruction Fine-Tuning (SFT):** Strictly separate curated dataset (grammar correction, rewriting, drafting, simple QA, explanations). Assistant-only loss masking so the model learns to answer rather than memorize prompts.
- **Stage 3 — Evaluation:** Training/val loss, perplexity ($\exp(\text{val\_loss})$), task-specific accuracy, repetition rate, generation speed, peak memory, and unseen generalization probes.

---

## 5. KV Caching & Inference Architecture

![Standard Autoregressive vs KV Caching Comparison](docs/images/pixir-kv-cache-inference.jpg)

### 5.1 Exact KV-Cache Memory Budget (Single Request, `B = 1`)

Formula per token across all 6 layers:

$$
\text{Bytes/token} = 2\ (\text{K and V}) \times 6\ (\text{layers}) \times 6\ (\text{heads}) \times 32\ (\text{d\_head}) \times \text{sizeof(dtype)}
$$

| Precision | Bytes / Token | Full 512-Token Context (`B=1`) | 8 Concurrent Users (`B=8`) |
| :--- | ---: | ---: | ---: |
| `FP32` (4 bytes) | 9,216 B (9.0 KiB) | 4,718,592 B (**4.50 MiB**) | 36.0 MiB |
| `FP16` / `BF16` (2 bytes) | 4,608 B (4.5 KiB) | 2,359,296 B (**2.25 MiB**) | 18.0 MiB |
| `INT8` (1 byte, Phase 9 exp.) | 2,304 B (2.25 KiB) | 1,179,648 B (**1.125 MiB**) | 9.0 MiB |

*(Because `PIXIR-4180K` is tiny, even unquantized KV cache fits effortlessly in CPU RAM — making it ideal for measuring cache-layout, allocation, eviction, and decode-overhead optimizations cleanly!)*

### 5.2 Important Conceptual Distinction
**KV caching reduces redundant compute during decode; it does NOT extend the 512-token context window.** Context extension requires positional-encoding adjustments (e.g., RoPE scaling), training/fine-tuning on longer contexts, and memory changes (explored only as a Phase 9 research study).

### 5.3 Benchmark Metrics Tracked
Every baseline and optimization logs: `TTFT` (Time to First Token), `tokens/sec`, `prefill time`, `decode time`, `cache memory`, and `peak memory` in [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md).

---

## 6. `PIXIR Search` — 9-Step Web Crawler & RAG Pipeline

![PIXIR Search 9-Step Web Crawler and RAG Pipeline](docs/images/pixir-search-rag-pipeline.jpg)

1. **URL Discovery:** Sitemaps, allowlisted permitted sources, and user-provided URLs.
2. **Polite Crawler:** Fetches pages honoring `robots.txt`, ToS, per-domain rate limits, timeouts, and crawl budgets.
3. **HTML Extraction:** Extracts main readable content; strips `<script>`, `<style>`, `<nav>`, footers, ads.
4. **Content Cleaning:** Unicode normalization, whitespace collapse, boilerplate/duplicate removal, quality scoring.
5. **Token-Aware Chunking:** Splits text on sentence boundaries with overlap sized to leave room in the 512-token prompt budget; preserves source URL, title, timestamp.
6. **Indexing:** Stores chunk metadata + searchable BM25/inverted index (and optional Vectorize / lightweight embedding index experiment).
7. **Query Processing & Retrieval:** Independent query layer (not delegated to the 4.18M model) handles query rewriting, filtering, ranking, and deduplication.
8. **Context Injection:** Packs top-ranked passages cleanly inside the strict 512-token cap alongside the user question.
9. **Answer Generation:** `PIXIR-4180K` generates a grounded response returned with clickable source URLs.

---

## 7. Infrastructure & Deployment Topology (Zero-Cost First)

![PIXIR Zero-Cost Infrastructure and Deployment Topology](docs/images/pixir-infrastructure-deployment.jpg)

- **GitHub:** Source code, docs, tests, issues, version control.
- **Google Colab (GPU):** Development, pretraining, SFT, benchmarking, export.
- **Google Drive:** Training checkpoints (crash recovery), datasets, experiment artifacts, backups.
- **Hugging Face Hub (Public):** `Sudhanshuu/pixir-4180k` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `training_config.json`, `README.md`, `LICENSE`).
- **Cloudflare (Free Tier):** DNS for `pixir.in` / `chat.pixir.in`, Pages (React/Next.js UI), Workers (API routing, validation, rate limits). **Cloudflare R2 is explicitly excluded initially** to avoid payment setup.
- **Separate Inference Host:** Runs the PyTorch inference engine (pulls weights from HF Hub); Worker calls it over HTTPS/SSE.
- **Optional v1 Database:** Cloudflare D1 or Supabase free tier (chat metadata, user records) — optional for initial prototype.

> **Experimental SLA disclaimer:** Free-tier hosting has rate limits and possible cold starts or temporary downtime.
