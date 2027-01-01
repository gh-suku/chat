# PIXIR Chat Frontend (`chat.pixir.in`)

Static, zero-build, Cloudflare Pages-ready web UI for `PIXIR-4180K` + `PIXIR Search` (no R2 bindings).

## Features (v1)
- SSE streaming responses (`sources` → `token`* → `done` / `error`) with **Stop** button (`AbortController`)
- Local conversation history (`localStorage`, schema-versioned with corrupt-JSON recovery)
- New / switch / delete conversation, Copy response, Regenerate last response
- **Web-Assisted** toggle + collapsible **Source References** with safe external links (`rel="noopener noreferrer"`)
- XSS-proof Markdown renderer (HTML escaped first; `http:` / `https:` URLs only)
- Honest model-limitation & free-tier resting status banner (`503` / `429` with Retry preserving draft)
- Responsive accessible layout (`375px`, `768px`, `1440px`)

## Cloudflare Pages Settings (Phase 10 Deploy)
- **Framework preset:** `None`
- **Build command:** *(empty)*
- **Build output directory:** `web/public`
- **Custom domain:** `chat.pixir.in`
- **API Route:** Bind `worker/` to `chat.pixir.in/api/*` (same-origin `/api`)

## Local Tests
```bash
cd web
node --test __tests__/*.test.mjs
```
