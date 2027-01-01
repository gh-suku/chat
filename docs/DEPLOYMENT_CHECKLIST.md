# PIXIR (`chat.pixir.in`) — Production Deployment, Monitoring & Launch Checklist (`v1.0`)

> **Phase 10 · Days 46–48 · Free-Tier First (ADR-004): zero Cloudflare R2 bindings, zero committed secrets (Rule 9).**

---

## 1. Cloudflare DNS & TLS Hardening (Day 46 · Hour 1)

1. In Cloudflare DNS for zone **`pixir.in`**:
   - **`chat.pixir.in`** → attached as Custom Domain on the **Cloudflare Pages** project (Cloudflare automatically provisions the proxied CNAME).
   - Confirm orange-cloud proxy is **enabled** on `chat.pixir.in`.
2. In **SSL/TLS → Overview**:
   - Set encryption mode to **`Full (strict)`**.
   - Enable **Always Use HTTPS** and **Automatic HTTPS Rewrites**.
   - Minimum TLS Version: **`TLS 1.2`**.
3. Verify security headers served by [`web/public/_headers`](../web/public/_headers):
   - `Content-Security-Policy` (zero `unsafe-inline`)
   - `X-Content-Type-Options: nosniff`
   - `X-Frame-Options: DENY`
   - `Referrer-Policy: strict-origin-when-cross-origin`
   - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
   - `Strict-Transport-Security: max-age=31536000; includeSubDomains` *(add `preload` only after confirming permanent HTTPS across all subdomains)*

---

## 2. Cloudflare Pages Frontend Deploy (`web/public`) (Day 46 · Hour 2)

1. Cloudflare Dashboard → **Workers & Pages → Create → Pages → Connect to Git** (`gh-suku/chat`, branch `main`).
2. Build settings (zero-build static ES modules):
   - **Framework preset:** `None`
   - **Build command:** *(leave empty)*
   - **Build output directory:** `web/public`
   - **R2 bucket bindings:** **NONE**
3. Add Custom Domain **`chat.pixir.in`** once the preview URL (`*.pages.dev`) passes smoke checks.

---

## 3. Cloudflare Worker API Router Deploy (`worker/`) (Day 46 · Hours 2–3)

Production config in [`worker/wrangler.toml`](../worker/wrangler.toml) locks `[env.production.vars]` `ALLOWED_ORIGINS = "https://chat.pixir.in"` (removing `localhost`!).

```bash
cd worker
# 1. Verify offline contract suite first
node --test test/index.test.mjs

# 2. Set production secrets (never commit values!)
npx wrangler secret put BACKEND_URL --env production
npx wrangler secret put PIXIR_BACKEND_SECRET --env production

# 3. Deploy production Worker
npx wrangler deploy --env production
```

4. In **Cloudflare Dashboard → Workers Routes** for zone `pixir.in`:
   - Route pattern: **`chat.pixir.in/api/*`** → Worker **`pixir-api-worker-production`** (or uncomment `routes = ...` in `worker/wrangler.toml`).
5. **Rate limiting note:** In-memory per-IP fixed-window limiting (`20 req / 60s`) protects the free-tier inference host against casual bursts, **but resets on isolate recycle**. For stronger public defense, optionally add a free Cloudflare WAF Rate Limiting rule on `/api/chat*` (`20 requests / 1 minute` per IP).
6. **Backend FastAPI host:** Follow [`docs/INFERENCE_RUNNER.md`](INFERENCE_RUNNER.md) with matching `PIXIR_BACKEND_SECRET`, `PIXIR_CORS_ORIGINS=https://chat.pixir.in`, and `PIXIR_ENABLE_SEARCH_ENDPOINT=false`.

---

## 4. Live Smoke Tests (`@pytest.mark.live`) (Day 46 · Hour 4)

Run once DNS + Pages + Worker are deployed:

```powershell
$env:PIXIR_LIVE_BASE_URL = "https://chat.pixir.in"
.\.venv\Scripts\python.exe -m pytest -m live -q

# Optional: actively trigger 429 guard (sends up to 25 tiny POSTs)
$env:PIXIR_CHECK_RATE_LIMIT = "1"
.\.venv\Scripts\python.exe -m pytest -m live -k rate_limit -q
```

Expected results:
- `GET /` → `200`, CSP / `nosniff` / `Referrer-Policy` present.
- `GET /api/health` → `200` (`ready: true`) when host is awake, **or** clean `503` resting JSON when sleeping; zero leaked `X-PIXIR-Backend-Secret` or tracebacks.
- `POST /api/chat/stream` → SSE frames (`sources`/`token`/`done`) or honest `503`/`429`.
- `POST /api/chat` (`web_search: true`) → valid `http`/`https` citation URLs or honest `503`/`429`.

---

## 5. Lightweight Monitoring & Free-Tier Cold-Start Note (Day 47 · Hour 1)

- **Uptime checks:** Point a free uptime monitor (e.g., UptimeRobot or Cloudflare Health Checks if available) at:
  - `https://chat.pixir.in/` (expect `200`, interval 5 min)
  - `https://chat.pixir.in/api/health` (accept `200` or `503` when intentionally resting the free-tier host)
- **Privacy-safe logging:** FastAPI `/metrics` stores aggregate counters only (request count, avg TTFT/latency, active streams) — **zero prompt text, zero IPs, zero PII**. Worker logs must not print `PIXIR_BACKEND_SECRET` or user prompts.
- **Incident / Cold-Start Note:** Because `chat.pixir.in` runs on free-tier infrastructure, the separate PyTorch inference host may sleep or restart. During sleep periods the Worker intentionally returns `503` with `"Experimental free-tier inference host is currently resting."`, and the UI displays a friendly Retry banner while preserving the user's draft.

---

## 6. Clean-Room Beta Walkthrough (Day 48 · Hour 1 — Closes **M3** & **M4**)

Check every box on **both desktop (`1440px`) and mobile (`375px`)** in an incognito browser:

- [ ] Landing page loads cleanly over HTTPS with zero console errors or horizontal overflow
- [ ] Honest status pill (`"Experimental 4.18M SLM · Free Tier"`) is visible
- [ ] **New conversation** + starter chip sends a message and streams tokens smoothly
- [ ] **Stop** button cancels an in-flight stream cleanly without freezing the composer
- [ ] **Grammar fix** and **Rewrite message** requests work end-to-end
- [ ] **Simple explanation** renders cleanly with XSS-safe Markdown formatting
- [ ] **Web-Assisted** toggle returns clickable source references (`rel="noopener noreferrer"`)
- [ ] **Copy** button shows confirmation toast and copies exact text
- [ ] **Regenerate** replaces the last assistant message cleanly
- [ ] Switching and deleting conversations in sidebar history persists across page reload
- [ ] With inference host stopped/resting, UI shows the honest `503` banner and **Retry** keeps the draft
- [ ] Final `v1.0` Git tag published **only** after all offline + live smoke checks pass
