# PIXIR-4180K — Phase 9 Optimization & Research Notes

> Empirical findings recorded on `2027-01-01` (CPU: `AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD`, PyTorch `2.16.0+cpu`, Python `3.14.0`, `PIXIR-4180K` `4,186,992` params, hash `4c68278a1604`).
> **Policy:** All exploratory ideas below are clearly marked as **experiments / future v2 directions**, NOT v1 commitments.

---

## 1. Attention Backend: `manual` vs `F.scaled_dot_product_attention` (`SDPA`)

| Seq Len `T` | Manual (ms) | SDPA (ms) | Speedup | Max Abs Diff (FP32) |
| ---: | ---: | ---: | ---: | ---: |
| `64` | `12.31` | `10.45` | **`1.18×`** | `9.24e-07` |
| `128` | `17.30` | `17.22` | `1.00×` | `9.54e-07` |
| `256` | `89.15` | `50.11` | **`1.78×`** | `1.07e-06` |
| `512` | `168.17` | `67.81` | **`2.48×`** | `1.07e-06` |

- **Takeaway:** `SDPA` is numerically identical (`<= 1.07e-06` FP32) with zero future leak verified by unit test, and accelerates `T=512` prefill by **`2.48×`** on CPU (and eliminates intermediate `[B, H, T, T]` score buffers). Default stays `"manual"` per Rule 3; `"sdpa"` ships as an opt-in inference flag (`model.set_attn_backend("sdpa")`).

### 1b. Colab Tesla T4 FP16 `manual` vs `SDPA` (`B=4`, fwd+bwd, commit `a15553f`)

| Seq Len `T` | Manual (`ms`) | SDPA (`ms`) | Speedup | Manual VRAM (`MiB`) | SDPA VRAM (`MiB`) | VRAM Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `33.74` | `31.85` | **`1.06×`** | `136.81` | `133.45` | `-2.5%` |
| `128` | `44.16` | `34.29` | **`1.29×`** | `178.61` | `164.09` | `-8.1%` |
| `256` | `50.92` | `37.11` | **`1.37×`** | `299.55` | `242.26` | `-19.1%` |
| `512` | `47.06` | `35.62` | **`1.32×`** | `619.59` | `402.06` | **`-35.1%`** (`-217.53 MiB`) |

- **Real PyTorch CUDA note:** Backward emits `UserWarning: Memory Efficient attention defaults to a non-deterministic algorithm`. Keeping `attn_backend="manual"` as default preserves deterministic debugging while opt-in `"sdpa"` delivers **`1.32×` faster `T=512` fwd+bwd** and **`-35.1%` peak VRAM** on T4!

---

## 2. KV-Cache Layout & Precision (`prompt=128, gen=64`, CPU)

| Mode | Time (ms) | `tok/s` | Cache Memory (512 ctx, `B=1`) | Max Abs Diff vs FP32 | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `dynamic_cat` (`use_cache=True`) | `375.8` | **`170.3`** | grows dynamically | `0.0` (ref) | Fast on tiny CPU tensors (L1/L2 cache hot) |
| `prealloc_fp32` (`KVCache`) | `496.7` | `128.9` | `4.50 MiB` (`4,718,592` B) | `0.0` (ref) | Clean bounded baseline |
| `prealloc_fp16` (`KVCache`) | `384.6` | **`166.4`** | **`2.25 MiB`** (`2,359,296` B, `-50%`) | `8.10e-05` | **Best bounded-mem/speed trade-off** |
| `prealloc_int8` (`Int8KVCache`) | `746.9` | `85.7` | **`1.266 MiB`** (`1.125 MiB` data + `0.141 MiB` scales, `-71.9%`) | `2.27e-03` | Experimental only (eager dequant overhead) |

- **Honest systems lesson:** Measuring beat guessing — on tiny CPU tensors (`192`-dim, 192 tokens), eager `prealloc_fp32` `copy_()` had slightly more overhead than `dynamic_cat`, whereas `prealloc_fp16` matched `dynamic_cat` speed while halving bounded cache RAM to `2.25 MiB`. On GPU (Phase 5 T4 FP16), eager manual ops were **kernel-launch bound** (`~8.2–11.4 ms/tok`), pointing to `SDPA` / `torch.compile` fusion as the true next GPU lever.

---

## 3. Weight-Only INT8 Quantization (`Int8WeightOnlyLinear`, CPU)

| Precision | Unique Storage (`B=1`) | Delta | Decode `tok/s` (`128+64`) | Max Abs Diff | Cosine Similarity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FP32` (baseline) | `15.97 MiB` (`16,747,968` B) | — | **`128.9`** | `0.0` | `1.000000` |
| `INT8` block Linears (tied emb kept FP32) | **`8.58 MiB`** (`8,992,128` B) | **`-46.3%`** | `100.1` (`-22.3%`) | `0.0210` | **`0.999889`** |

- **Verdict:** Keep `quantize_linear_layers_int8` as an experimental flag (excellent `-46.3%` footprint win with `0.999889` cosine fidelity, but eager Python dequant slows CPU decode without fused INT8 GEMM kernels such as `llama.cpp` / ONNX Runtime / CUDA marlin).

### 3b. Trained `v0.2-instruct` FP32 vs `Int8WeightOnlyLinear` Quality Check (CPU, `a15553f`)

Evaluated on the first `200` rows of held-out `sft_test.jsonl` + all `5` `DEFAULT_GRAMMAR_FIXTURES` (`max_new_tokens=48`, greedy):

| Variant | Storage (`MiB`) | `test_loss_200` | `ppl_200` | Grammar Norm Acc | Grammar Mean F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fp32` | `15.97` | `2.8305` | `16.95` | `0.0` | `0.5883` |
| `int8_w` | **`8.58`** (`-46.3%`) | **`2.8307`** (`+0.0002`) | **`16.96`** (`+0.01`) | `0.0` | **`0.5883`** (`Δ = 0.0000`) |

- **Takeaway:** Weight-only INT8 preserves trained `v0.2-instruct` quality almost identically (`+0.0002` loss, `+0.01` ppl, identical grammar F1) while shrinking unique weights by `-46.3%`. It stays experimental solely due to eager Python dequant speed (`100.1` vs `128.9 tok/s` CPU) — a great post-v1.0 target for fused INT8 kernels.

---

## 4. Context-Window & RoPE Feasibility Study (`> 512` Tokens)

- Verified directly: calling `PIXIRModel` with `T=513` raises `ValueError: Sequence length T=513 out of valid range [1, 512].`
- **Why KV caching does NOT extend context:** caching only avoids recomputing past K/V tensors; RoPE frequency tables and causal mask buffers end at `512`, and the model has never seen relative distances `> 511` during pretraining. Extending context to `1024`/`2048` requires **RoPE base / NTK / YaRN scaling + continued fine-tuning** on longer packed sequences.

---

## 5. Future Research Directions (Post-v1.0 — Not v1 Promises)

1. **Tokenizer fertility:** Compare `8,192` vs `16,384` vocab on grammar typo correction vs RAG context efficiency (fewer tokens per chunk inside 512 ctx!).
2. **Fused GPU decode (`torch.compile` / CUDA Graphs):** Directly attacks the Tesla T4 kernel-launch bottleneck measured in Phase 5 (`~8.2–11.4 ms/tok`).
3. **Hybrid RAG:** Combine Okapi BM25 baseline with a tiny dense embedding model (`bge-micro` / Cloudflare Vectorize) for paraphrase recall.
4. **SFT `v0.3-instruct` data recipe:** Longer epochs (`bad_evals=0/4` at step 1410), non-identity-weighted grammar pairs to defeat CoEdIT copy-bias, and dedicated `message_drafting` examples.
5. **Speculative decoding / Distillation:** Separate clearly labeled research branches (never altering the scratch-built claim of `PIXIR-4180K`).
