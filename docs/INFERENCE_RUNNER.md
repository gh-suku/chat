# PIXIR Inference Runner & Worker Deployment Guide

> Free-tier first topology (ADR-004): **NO Cloudflare R2** bindings, zero committed secrets (Rule 9).

## 1. Local FastAPI Server

Install API extras in `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn httpx
```

Run against a local Hugging Face bundle (or set `PIXIR_LOAD_FROM_HF=true` to pull `Sudhanshuu/pixir-4180k @ v0.2-instruct`):

```powershell
$env:PIXIR_MODEL_DIR = "C:\path\to\hf_v0_2_instruct"
$env:PIXIR_BACKEND_SECRET = "replace-with-random-secret"
$env:PIXIR_CORS_ORIGINS = "https://chat.pixir.in,http://localhost:3000"
.\.venv\Scripts\python.exe -m uvicorn pixir.api.app:build_app_from_env --factory --host 127.0.0.1 --port 8000
```

## 2. Environment Variables (Placeholders Only)

| Variable | Where | Purpose |
| :--- | :--- | :--- |
| `PIXIR_MODEL_DIR` | FastAPI host | Local HF-format bundle (`model.safetensors` + configs) |
| `PIXIR_LOAD_FROM_HF` | FastAPI host | `true` to load `PIXIR_HF_REPO_ID` @ `PIXIR_HF_REVISION` |
| `PIXIR_HF_REPO_ID` | FastAPI host | Default: `Sudhanshuu/pixir-4180k` |
| `PIXIR_HF_REVISION` | FastAPI host | Default: `v0.2-instruct` |
| `PIXIR_DEVICE` | FastAPI host | `auto` / `cpu` / `cuda` |
| `PIXIR_BACKEND_SECRET` | FastAPI + Worker secret | Constant-time shared auth header (`X-PIXIR-Backend-Secret`) |
| `PIXIR_ENABLE_SEARCH_ENDPOINT` | FastAPI host | `false` by default (gates `/search` debug endpoint) |
| `PIXIR_REQUEST_TIMEOUT_S` | FastAPI host | Per-stream generation timeout (default `30`) |
| `BACKEND_URL` | CF Worker secret | HTTPS origin of separate inference host |

## 3. Cloudflare Worker (`worker/`)

```bash
cd worker
# Test contract offline using Node 24 native TS stripping:
node --test test/index.test.mjs

# Set secrets when ready to deploy (Phase 10):
wrangler secret put BACKEND_URL
wrangler secret put PIXIR_BACKEND_SECRET
wrangler deploy
```

> **Honest SLA:** Free-tier inference hosts may sleep, hit rate limits (`429`), or return `503` while resting.
