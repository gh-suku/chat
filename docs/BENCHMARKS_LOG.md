# PIXIR — Append-Only Benchmarks & Evaluation Log

> **MANDATORY RULE ([RULES.md](../RULES.md) — Rule 8):**
> Record a reproducible **baseline** before every optimization. **Never overwrite prior rows** — append new rows chronologically with commit SHA, config, seed, and hardware details.

---

## 1. Model Parameter & Memory Baseline Audit (Theoretical — Verified Pre-Code)

*To be confirmed against live PyTorch `scripts/count_params.py` in Phase 2 · Day 6.*

| Date | Variant | Vocab | `d_model` | Layers | Heads | `d_ff` | Biases | Tied Emb | Total Params | KV Cache / 512 ctx (`FP16`) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| 2027-01-01 | Provisional Spec (`Context.txt`) | 8,192 | 192 | 6 | 6 | 736 | Linear+LN | Yes | `4,168,512` | `2.25 MiB` | Theoretical |
| 2027-01-01 | Option A (exact 4.18M) | 8,192 | 192 | 6 | 6 | 741 | Linear+LN | Yes | `4,180,062` | `2.25 MiB` | Candidate |
| 2027-01-01 | Option B (mult of 8) | 8,192 | 192 | 6 | 6 | 744 | Linear+LN | Yes | `4,186,992` | `2.25 MiB` | Candidate |
| 2027-01-01 | Option C (no linear bias) | 8,192 | 192 | 6 | 6 | 745 | LN only | Yes | `4,179,072` | `2.25 MiB` | Candidate |
| 2027-01-01 | **LOCKED (ADR-007, hash `4c68278a1604`)** | 8,192 | 192 | 6 | 6 | **744** | Linear+LN | Yes | **`4,186,992`** | `2.25 MiB` | **Locked v1** (`#0023`) |
| 2027-01-01 | **LIVE `PIXIRModel` Audit (hash `4c68278a1604`)** | 8,192 | 192 | 6 | 6 | **744** | Linear+LN | Yes | **`4,186,992`** | `2.25 MiB` | **Verified Live** (`#0027`, `tied_skipped=1`, `0` non-trainable, buffers `1,671,168`) |
| 2027-01-01 | **Colab T4 GPU Edge Probe (`1c22d53`, eval `B=1/8, T=1/512`)** | 8,192 | 192 | 6 | 6 | **744** | Linear+LN | Yes | **`4,186,992`** | `2.25 MiB` | **Peak CUDA VRAM `378.02 MiB`** (`#0029`, `199 passed in 8.09s`) |

---

## 2. Training & Evaluation Runs (Append Only)

| Run ID | Date | Stage | Commit SHA | Hardware | Dataset / Split | Steps / Tokens | Train Loss | Val Loss | Perplexity | Task Acc | Repetition Rate | Notes / Doc Entry |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| *(Phase 3)* | — | Pretrain | — | Colab GPU | — | — | — | — | — | — | — | First entry expected Day 15–17 |
| `pretrain-dryrun-01` | 2027-01-01 | Pretrain (drill) | `HEAD` (Day 15) | Colab Tesla T4 (`fp16`) | `pretrain_fineweb_v1` | `100` steps / `1.64M` toks | `9.0426 → 6.7006` | `6.7075` | `818.52` | — | — | Smooth `50→51` resume after restart; `~63k tok/s` (`#0035`) |
| `pretrain-v1-base` | 2027-01-01 | Stage 1 Pretrain (`v0.1-base`) | Day 16 (hash `4c68278a1604`) | Colab Tesla T4 (`fp16`) | `fineweb-edu` `sample-10BT` (`ODC-By v1.0`, `train.bin` `74.96M` / `val.bin` `3.95M`) | `4,575` steps / `74,956,800` toks | `9.0507 → 4.0792` | **`4.0759`** | **`58.90`** | — | Greedy loop (expected pre-sampling) | `21m 41s` @ `~61k tok/s`; zero NaNs; monotonic val drop (`#0036`) |
| `m1-hf-release` | 2027-01-01 | **M1 HF Release (`v0.1-base`)** | `Sudhanshuu/pixir-4180k @ v0.1-base` | Colab Tesla T4 | Exported bundle (`8` files, `17.3 MB`) | `4,575` / `74.96M` toks | `4.0792` | **`4.0759`** | **`58.90`** | — | Sampled probes clean (`temp=0.8, top_p=0.9, rep=1.15`) | Fresh `snapshot_download` reload OK, `tied=True`, `4,186,992` params (`#0038`) |
| `sft-v1-run` | 2027-01-01 | Stage 2 SFT (`v0.2-instruct` cand.) | `b5fbf48` | Colab Tesla T4 (`fp16`) | `sft_v1` Option A (`apache-2.0`; `15,013` tr / `834` va; `0` exact & `0` 13-gram vs `pretrain_val.bin`) | `1,410` steps (3 ep) / `3.42M` asst toks (`23.08M` tot) | `3.7120 → 2.6797` | **`2.7769`** | **`16.07`** | *(Pending Day 21)* | *(Pending Day 21)* | Monotonic drop (`bad_evals=0/4`); prompt-inclusive `rep_penalty=1.15` hurt grammar probe; fixed in `#0044` |
| `sft-v1-eval` | 2027-01-01 | Stage 3 Eval (`sft_test.jsonl`, `834` rows) | `b5fbf48` + `#0044` | Colab Tesla T4 (`fp16`) | Held-out `sft_test.jsonl` (`61,739` asst toks) | `120` gen rows (greedy, `rep=1.05`, `penalize_prompt=False`) | — | **`2.7880`** (test) | **`16.25`** (test) | Norm Acc `0.83%` (F1 `0.515`; GEC F1 `0.837`, PPL `2.59`) | **`0.128`** overall (GEC `0.055`, QA `0.404`) | `empty_rate=0%`; failure modes: GEC copy-bias, open-QA loops, hallucinations w/o RAG, `message_drafting` scarce (`19` tr / `1` te) (`#0045`) |
| `v0.2-instruct-hf` | 2027-01-01 | **HF Release (`v0.2-instruct`)** | `Sudhanshuu/pixir-4180k @ v0.2-instruct` | Colab Tesla T4 | Exported bundle (`8` files, `17.3 MB`) | `1,410` SFT steps / `3.42M` asst toks | `2.6797` | **`2.7769`** (val) / **`2.7880`** (test) | **`16.07`** (val) / **`16.25`** (test) | Norm Acc `0.83%` (F1 `0.515`) | `0.128` overall | Fresh `snapshot_download` reload OK, `tied=True`, `4,186,992` params, matching greedy probe (`#0046`) |

---

## 3. Inference & KV-Cache Benchmarks (Append Only)

| Bench ID | Date | Commit SHA | Mode | Attention Backend | Precision | Hardware | Prompt Len | Gen Len | TTFT (ms) | Prefill (ms) | Decode (ms/tok) | Tokens/sec | KV Cache Mem | Peak RAM/VRAM | Doc Entry |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| *(Phase 5)* | — | — | No Cache (baseline) | Manual | FP32 | — | — | — | — | — | — | — | `0 B` | — | First baseline expected Day 25 |
| *(Phase 5)* | — | — | KV Cache | Manual | FP32 | — | — | — | — | — | — | — | — | — | Expected Day 25 |
| `cpu-fp32-p16-g32-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 32 | `12.12` | `12.02` | `13.34` | `75.8` | `0 B` | `0.01 MiB`* | `#0049` (`warmup=1, rep=2, seed=42`) |
| `cpu-fp32-p16-g32-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 32 | `11.94` | `11.85` | `7.94` | `124.9` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**1.65×** tok/s) |
| `cpu-fp32-p16-g64-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 64 | `15.18` | `15.06` | `15.45` | `64.8` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p16-g64-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 64 | `14.04` | `13.94` | `10.63` | `95.0` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**1.47×** tok/s) |
| `cpu-fp32-p16-g128-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 128 | `14.01` | `13.90` | `22.24` | `45.1` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p16-g128-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 16 | 128 | `10.76` | `10.67` | `7.79` | `128.4` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**2.85×** tok/s) |
| `cpu-fp32-p64-g32-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 32 | `16.18` | `16.10` | `16.72` | `59.9` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p64-g32-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 32 | `16.98` | `16.88` | `7.66` | `126.8` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**2.12×** tok/s) |
| `cpu-fp32-p64-g64-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 64 | `16.10` | `15.97` | `22.63` | `44.5` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p64-g64-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 64 | `17.02` | `16.90` | `7.48` | `131.2` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**2.95×** tok/s) |
| `cpu-fp32-p64-g128-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 128 | `19.03` | `18.93` | `26.58` | `38.5` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p64-g128-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 64 | 128 | `15.65` | `15.56` | `8.42` | `118.1` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**3.07×** tok/s) |
| `cpu-fp32-p128-g32-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 32 | `21.86` | `21.77` | `24.31` | `41.3` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p128-g32-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 32 | `26.95` | `26.72` | `12.21` | `79.3` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**1.92×** tok/s) |
| `cpu-fp32-p128-g64-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 64 | `24.07` | `23.97` | `26.44` | `38.0` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p128-g64-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 64 | `23.53` | `23.41` | `8.84` | `112.4` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**2.96×** tok/s) |
| `cpu-fp32-p128-g128-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 128 | `20.19` | `20.09` | `29.70` | `33.8` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p128-g128-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 128 | 128 | `24.10` | `23.98` | `7.71` | `128.1` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**3.79×** tok/s) |
| `cpu-fp32-p256-g32-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 32 | `31.60` | `31.50` | `40.85` | `24.7` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p256-g32-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 32 | `41.06` | `40.93` | `7.74` | `114.0` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**4.62×** tok/s) |
| `cpu-fp32-p256-g64-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 64 | `35.79` | `35.68` | `44.55` | `22.5` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p256-g64-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 64 | `33.77` | `33.66` | `7.44` | `127.4` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**5.66×** tok/s) |
| `cpu-fp32-p256-g128-nc` | 2027-01-01 | `6ab25bd` | No Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 128 | `38.04` | `37.91` | `50.47` | `19.9` | `0 B` | `0.01 MiB`* | `#0049` |
| `cpu-fp32-p256-g128-kv` | 2027-01-01 | `6ab25bd` | KV Cache | Manual | FP32 | AMD64 Family 25 CPU | 256 | 128 | `38.68` | `38.58` | `7.76` | `125.2` | `4.50 MiB` | `0.01 MiB`* | `#0049` (**6.29×** tok/s, **6.50×** decode latency) |

*\*CPU `tracemalloc` reports Python heap delta only, not PyTorch C++ allocator memory; Colab CUDA uses `torch.cuda.max_memory_allocated()` for real VRAM.*
| `t4-fp16-p16-g32-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 16 | 32 | `9.31` | `9.26` | `9.20` | `108.7` | `0 B` | `19.28 MiB` | `#0050` (`warmup=2, rep=3`) |
| `t4-fp16-p16-g32-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 16 | 32 | `8.82` | `8.75` | `8.21` | `121.6` | `2.25 MiB` | `20.32 MiB` | `#0050` (kernel-launch bound) |
| `t4-fp16-p16-g64-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 16 | 64 | `9.34` | `9.29` | `9.45` | `105.9` | `0 B` | `21.12 MiB` | `#0050` |
| `t4-fp16-p16-g64-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 16 | 64 | `8.79` | `8.71` | `8.73` | `114.5` | `2.25 MiB` | `20.32 MiB` | `#0050` |
| `t4-fp16-p16-g128-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 16 | 128 | `9.16` | `9.11` | `8.89` | `112.6` | `0 B` | `22.67 MiB` | `#0050` |
| `t4-fp16-p16-g128-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 16 | 128 | `8.84` | `8.79` | `8.46` | `118.1` | `2.25 MiB` | `20.32 MiB` | `#0050` |
| `t4-fp16-p64-g32-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 64 | 32 | `8.46` | `8.41` | `8.68` | `115.4` | `0 B` | `21.37 MiB` | `#0050` |
| `t4-fp16-p64-g32-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 64 | 32 | `13.24` | `13.16` | `11.06` | `89.9` | `2.25 MiB` | `21.08 MiB` | `#0050` |
| `t4-fp16-p64-g64-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 64 | 64 | `10.55` | `10.49` | `11.06` | `90.4` | `0 B` | `21.89 MiB` | `#0050` |
| `t4-fp16-p64-g64-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 64 | 64 | `8.93` | `8.88` | `8.63` | `115.8` | `2.25 MiB` | `21.08 MiB` | `#0050` |
| `t4-fp16-p64-g128-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 64 | 128 | `8.26` | `8.22` | `8.65` | `115.6` | `0 B` | `24.14 MiB` | `#0050` |
| `t4-fp16-p64-g128-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 64 | 128 | `11.62` | `11.57` | `11.35` | `88.0` | `2.25 MiB` | `21.08 MiB` | `#0050` |
| `t4-fp16-p128-g32-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 128 | 32 | `8.31` | `8.26` | `8.42` | `116.7` | `0 B` | `22.82 MiB` | `#0050` |
| `t4-fp16-p128-g32-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 128 | 32 | `9.04` | `8.99` | `9.14` | `109.4` | `2.25 MiB` | `22.10 MiB` | `#0050` |
| `t4-fp16-p128-g64-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 128 | 64 | `8.38` | `8.33` | `8.59` | `116.5` | `0 B` | `24.15 MiB` | `#0050` |
| `t4-fp16-p128-g64-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 128 | 64 | `8.82` | `8.75` | `8.40` | `118.9` | `2.25 MiB` | `22.10 MiB` | `#0050` |
| `t4-fp16-p128-g128-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 128 | 128 | `11.30` | `11.22` | `11.39` | `87.8` | `0 B` | `27.89 MiB` | `#0050` |
| `t4-fp16-p128-g128-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 128 | 128 | `9.12` | `9.08` | `8.52` | `117.4` | `2.25 MiB` | `22.10 MiB` | `#0050` (`-20.8%` VRAM) |
| `t4-fp16-p256-g32-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 256 | 32 | `8.28` | `8.23` | `8.44` | `118.6` | `0 B` | `28.16 MiB` | `#0050` |
| `t4-fp16-p256-g32-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 256 | 32 | `8.70` | `8.66` | `8.70` | `114.9` | `2.25 MiB` | `24.15 MiB` | `#0050` |
| `t4-fp16-p256-g64-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 256 | 64 | `10.86` | `10.79` | `11.28` | `89.0` | `0 B` | `29.60 MiB` | `#0050` |
| `t4-fp16-p256-g64-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 256 | 64 | `11.24` | `11.17` | `10.95` | `91.3` | `2.25 MiB` | `24.15 MiB` | `#0050` |
| `t4-fp16-p256-g128-nc` | 2027-01-01 | `0641a6a` | No Cache | Manual | FP16 | Tesla T4 | 256 | 128 | `8.82` | `8.76` | `9.48` | `105.6` | `0 B` | `33.34 MiB` | `#0050` |
| `t4-fp16-p256-g128-kv` | 2027-01-01 | `0641a6a` | KV Cache | Manual | FP16 | Tesla T4 | 256 | 128 | `13.46` | `13.36` | `10.98` | `90.9` | `2.25 MiB` | `24.15 MiB` | `#0050` (**`-27.6%` peak VRAM!**) |

*\*Tesla T4 key insight (Phase 9 hypothesis): at 4.18M params, GPU execution is **CUDA kernel-launch bound** (`~8.2–11.4 ms/tok` for both modes across manual ops), while KV cache keeps VRAM strictly flat per prompt length (`-9.19 MiB` / `-27.6%` at `256+128`). On CPU FP32 (compute-bound), KV cache yields up to **`6.29×` faster `tokens/sec`**.*

---

## 4. Optimization Experiments (Phase 9+ — Append Only)

| Exp ID | Date | Hypothesis | Change vs Baseline | Speed Delta | Memory Delta | Quality / PPL Delta | Keep? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *(Phase 9)* | — | SDPA vs Manual | — | — | — | — | — | Expected Day 42 |
| `opt-sdpa-t64` | 2027-01-01 | SDPA prefill (`T=64`) beats manual CPU | `attn_backend="sdpa"` vs `"manual"` | **`1.18×`** (`12.31 → 10.45 ms`) | Lower attn temp | `max_diff=9.24e-07` | **Yes (opt-in)** | ADR-008 (`#0054`) |
| `opt-sdpa-t256` | 2027-01-01 | SDPA prefill (`T=256`) beats manual CPU | `attn_backend="sdpa"` vs `"manual"` | **`1.78×`** (`89.15 → 50.11 ms`) | Lower attn temp | `max_diff=1.07e-06` | **Yes (opt-in)** | ADR-008 (`#0054`) |
| `opt-sdpa-t512` | 2027-01-01 | SDPA prefill (`T=512`) beats manual CPU | `attn_backend="sdpa"` vs `"manual"` | **`2.48×`** (`168.17 → 67.81 ms`) | Lower attn temp | `max_diff=1.07e-06` | **Yes (opt-in)** | ADR-008 (`#0054`) |
| `opt-kv-dyncat` | 2027-01-01 | Prealloc vs dynamic `torch.cat` (`128+64` CPU) | `use_cache=True` vs `prealloc_fp32` | `170.3` vs `128.9 tok/s` (`dynamic` faster on tiny CPU!) | Dynamic growth | `0.0` (ref) | Note only | Honest baseline win for L1-hot cat (`#0054`) |
| `opt-kv-fp16` | 2027-01-01 | FP16 KV cuts RAM 50% at near-peak speed | `KVCache(fp16)` vs `prealloc_fp32` | **`1.29×`** (`128.9 → 166.4 tok/s`) | **`-50%`** (`4.50 → 2.25 MiB`) | `max_diff=8.10e-05` | **Yes (opt-in)** | ADR-008 (`#0054`) |
| `opt-kv-int8` | 2027-01-01 | INT8 KV cuts RAM >70% | `Int8KVCache` vs `prealloc_fp32` | `0.66×` (`128.9 → 85.7 tok/s`, eager dequant) | **`-71.9%`** (`1.266 MiB` incl. scales) | `max_diff=2.27e-03` | Experimental | Needs fused kernel (`#0054`) |
| `opt-w-int8` | 2027-01-01 | Weight-only INT8 shrinks model ~2× | `Int8WeightOnlyLinear` vs `FP32` | `0.78×` (`128.9 → 100.1 tok/s`, eager dequant) | **`-46.3%`** (`15.97 → 8.58 MiB`) | `max_diff=0.0210`, `cos=0.999889` | Experimental | Needs fused INT8 GEMM (`#0054`) |
| `opt-sdpa-t4-t64` | 2027-01-01 | SDPA T4 FP16 `B=4` fwd+bwd (`T=64`) | `attn_backend="sdpa"` vs `"manual"` (`a15553f`) | **`1.06×`** (`33.74 → 31.85 ms`) | `-2.5%` (`136.81 → 133.45 MiB`) | Non-det bwd warn* | **Yes (opt-in)** | Tesla T4 FP16 (`#0055`) |
| `opt-sdpa-t4-t128` | 2027-01-01 | SDPA T4 FP16 `B=4` fwd+bwd (`T=128`) | `attn_backend="sdpa"` vs `"manual"` (`a15553f`) | **`1.29×`** (`44.16 → 34.29 ms`) | `-8.1%` (`178.61 → 164.09 MiB`) | Non-det bwd warn* | **Yes (opt-in)** | Tesla T4 FP16 (`#0055`) |
| `opt-sdpa-t4-t256` | 2027-01-01 | SDPA T4 FP16 `B=4` fwd+bwd (`T=256`) | `attn_backend="sdpa"` vs `"manual"` (`a15553f`) | **`1.37×`** (`50.92 → 37.11 ms`) | `-19.1%` (`299.55 → 242.26 MiB`) | Non-det bwd warn* | **Yes (opt-in)** | Tesla T4 FP16 (`#0055`) |
| `opt-sdpa-t4-t512` | 2027-01-01 | SDPA T4 FP16 `B=4` fwd+bwd (`T=512`) | `attn_backend="sdpa"` vs `"manual"` (`a15553f`) | **`1.32×`** (`47.06 → 35.62 ms`) | **`-35.1%`** (`619.59 → 402.06 MiB`) | Non-det bwd warn* | **Yes (opt-in)** | Tesla T4 FP16 (`#0055`) |
| `opt-w-int8-eval` | 2027-01-01 | Trained `v0.2-instruct` INT8 Stage 3 eval | `Int8WeightOnlyLinear` vs `FP32` (200 test + 5 GEC) | *(CPU speed in `opt-w-int8`)* | **`-46.3%`** (`15.97 → 8.58 MiB`) | **`loss +0.0002` (`2.8305→2.8307`), `ppl +0.01` (`16.95→16.96`), GEC F1 `0.5883` (`Δ=0`)** | Experimental | Quality preserved; eager slow (`#0055`) |

*\*PyTorch CUDA warning: Memory Efficient attention defaults to a non-deterministic backward algorithm — another reason `attn_backend="manual"` remains the reproducible default.*


---

## 5. Tokenizer Efficiency & Fertility Benchmarks (Append Only)

| Tok ID | Date | Commit SHA | Hardware | Vocab | Corpus & SHA-256 (prefix) | Category | Samples | Tokens | Words | Chars/Tok | Toks/Word | UNK Rate | Round-Trip | Status / Doc Entry |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`) | `grammar` | 4 | 55 | 36 | `3.58` | `1.53` | `0.00%` | OK | Frozen v1 (`#0021`) |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`) | `chat` | 4 | 48 | 35 | `3.79` | `1.37` | `0.00%` | OK | Frozen v1 (`#0021`) |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`) | `qa` | 4 | 39 | 31 | `4.90` | `1.26` | `0.00%` | OK | Frozen v1 (`#0021`) |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`) | `unicode_edge` | 3 | 98 | 30 | `1.53` | `3.27` | `0.00%` | OK | Frozen v1 (`#0021`) |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`, offset 10500) | `corpus_sample` | 100 | 98,578 | 63,090 | `3.88` | `1.56` | `0.00%` | OK | Frozen v1 (`#0021`) |
| `tokenizer_v1` | 2027-01-01 | `803fddb` (model `09c516b`) | Colab | 8,192 | `fineweb-edu` 50 MiB (`8da3b6d8acd50fbc`) | **`overall`** | **115** | **98,818** | **63,222** | **`3.87`** | **`1.56`** | **`0.00%`** | **OK** | **Frozen v1 (`#0021`)** |
