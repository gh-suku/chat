import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { handleRequest, resetRateLimiter } from "../src/index.ts";

test.beforeEach(() => {
  resetRateLimiter();
});

test("CORS preflight allows chat.pixir.in and omits unknown origins", async () => {
  const ok = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "OPTIONS",
      headers: { Origin: "https://chat.pixir.in" },
    }),
    {}
  );
  assert.equal(ok.status, 204);
  assert.equal(ok.headers.get("Access-Control-Allow-Origin"), "https://chat.pixir.in");

  const denied = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "OPTIONS",
      headers: { Origin: "https://evil.example" },
    }),
    {}
  );
  assert.equal(denied.headers.get("Access-Control-Allow-Origin"), null);
});

test("proxies /api/health and injects backend secret without leaking it", async () => {
  let seenSecret = null;
  let seenUrl = null;
  const mockFetch = async (url, init) => {
    seenUrl = url;
    seenSecret = init.headers["X-PIXIR-Backend-Secret"];
    return new Response(JSON.stringify({ status: "ok", ready: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  const resp = await handleRequest(
    new Request("https://chat.pixir.in/api/health", {
      headers: { Origin: "https://chat.pixir.in" },
    }),
    { BACKEND_URL: "https://infer.example.com/", PIXIR_BACKEND_SECRET: "worker-secret-123" },
    mockFetch
  );
  assert.equal(resp.status, 200);
  assert.equal(seenUrl, "https://infer.example.com/health");
  assert.equal(seenSecret, "worker-secret-123");
  assert.equal(resp.headers.get("X-PIXIR-Backend-Secret"), null);
  assert.equal((await resp.json()).ready, true);
});

test("passes through SSE stream headers and body chunks", async () => {
  const sseBody = 'event: token\ndata: {"text":"hi"}\n\nevent: done\ndata: {"chunks":1}\n\n';
  const mockFetch = async () =>
    new Response(sseBody, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });

  const resp = await handleRequest(
    new Request("https://chat.pixir.in/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", "CF-Connecting-IP": "1.2.3.4" },
      body: JSON.stringify({ prompt: "Hi" }),
    }),
    { BACKEND_URL: "https://infer.example.com" },
    mockFetch
  );
  assert.equal(resp.status, 200);
  assert.equal(resp.headers.get("Content-Type"), "text/event-stream");
  assert.equal(resp.headers.get("Cache-Control"), "no-cache, no-transform");
  assert.equal(await resp.text(), sseBody);
});

test("returns 503 when backend is unconfigured or offline, 413 on oversized body, 429 on rate limit", async () => {
  const unconf = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "POST",
      body: JSON.stringify({ prompt: "Hi" }),
    }),
    {}
  );
  assert.equal(unconf.status, 503);

  const offline = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "POST",
      body: JSON.stringify({ prompt: "Hi" }),
    }),
    { BACKEND_URL: "https://infer.example.com" },
    async () => {
      throw new Error("ECONNREFUSED");
    }
  );
  assert.equal(offline.status, 503);
  assert.match((await offline.json()).message, /resting/i);

  const big = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "POST",
      body: JSON.stringify({ prompt: "x".repeat(200) }),
    }),
    { BACKEND_URL: "https://infer.example.com", MAX_BODY_BYTES: "50" },
    async () => new Response("{}")
  );
  assert.equal(big.status, 413);

  const okFetch = async () => new Response(JSON.stringify({ reply: "ok" }), { status: 200 });
  const env = {
    BACKEND_URL: "https://infer.example.com",
    RATE_LIMIT_MAX_REQUESTS: "2",
    RATE_LIMIT_WINDOW_MS: "60000",
  };
  const req1 = () =>
    handleRequest(
      new Request("https://chat.pixir.in/api/chat", {
        method: "POST",
        headers: { "CF-Connecting-IP": "9.9.9.9" },
        body: JSON.stringify({ prompt: "Hi" }),
      }),
      env,
      okFetch
    );
  assert.equal((await req1()).status, 200);
  assert.equal((await req1()).status, 200);
  const limited = await req1();
  assert.equal(limited.status, 429);
  assert.ok(limited.headers.get("Retry-After"));
});

test("security headers and production wrangler.toml config lock CORS without R2", async () => {
  const resp = await handleRequest(
    new Request("https://chat.pixir.in/api/chat", {
      method: "OPTIONS",
      headers: { Origin: "https://chat.pixir.in" },
    }),
    {}
  );
  assert.equal(resp.headers.get("X-Content-Type-Options"), "nosniff");
  assert.equal(resp.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin");
  assert.equal(resp.headers.get("X-Frame-Options"), "DENY");

  const wrangler = fs.readFileSync(path.resolve(import.meta.dirname, "../wrangler.toml"), "utf-8");
  assert.ok(wrangler.includes("[env.production.vars]"));
  assert.ok(wrangler.includes('ALLOWED_ORIGINS = "https://chat.pixir.in"'));
  assert.ok(!/^\s*\[\[r2_buckets\]\]/m.test(wrangler));
});
