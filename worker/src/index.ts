/**
 * Cloudflare Worker API Router for chat.pixir.in (Phase 7 · Day 35).
 * Free-tier first: zero R2 bindings, SSE pass-through, CORS allowlist,
 * per-IP rate limiting, body-size guard, and graceful 503 offline fallback.
 */

export interface Env {
  BACKEND_URL?: string;
  PIXIR_BACKEND_SECRET?: string;
  ALLOWED_ORIGINS?: string;
  RATE_LIMIT_MAX_REQUESTS?: string;
  RATE_LIMIT_WINDOW_MS?: string;
  MAX_BODY_BYTES?: string;
}

interface RateBucket {
  count: number;
  resetAt: number;
}

const ROUTE_MAP: Record<string, { method: string; backendPath: string }> = {
  "/api/health": { method: "GET", backendPath: "/health" },
  "/api/chat": { method: "POST", backendPath: "/chat" },
  "/api/chat/stream": { method: "POST", backendPath: "/chat/stream" },
};

const DEFAULT_ORIGINS = [
  "https://chat.pixir.in",
  "http://localhost:3000",
  "http://127.0.0.1:3000",
];

const rateBuckets = new Map<string, RateBucket>();

export function resetRateLimiter(): void {
  rateBuckets.clear();
}

function parseAllowedOrigins(raw?: string): string[] {
  if (!raw || !raw.trim()) return DEFAULT_ORIGINS;
  return raw
    .split(",")
    .map((o) => o.trim())
    .filter(Boolean);
}

function corsHeaders(origin: string | null, allowed: string[]): Record<string, string> {
  const headers: Record<string, string> = {
    Vary: "Origin",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-Request-ID",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
  };
  if (origin && allowed.includes(origin)) {
    headers["Access-Control-Allow-Origin"] = origin;
  }
  return headers;
}

function checkRateLimit(clientKey: string, maxReq: number, windowMs: number, now: number): boolean {
  const current = rateBuckets.get(clientKey);
  if (!current || now >= current.resetAt) {
    rateBuckets.set(clientKey, { count: 1, resetAt: now + windowMs });
    return true;
  }
  if (current.count >= maxReq) {
    return false;
  }
  current.count += 1;
  return true;
}

function jsonResponse(
  status: number,
  body: Record<string, unknown>,
  extraHeaders: Record<string, string>
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...extraHeaders,
    },
  });
}

export async function handleRequest(
  request: Request,
  env: Env,
  fetchImpl: typeof fetch = fetch
): Promise<Response> {
  const url = new URL(request.url);
  const allowed = parseAllowedOrigins(env.ALLOWED_ORIGINS);
  const origin = request.headers.get("Origin");
  const baseHeaders = corsHeaders(origin, allowed);

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: baseHeaders });
  }

  const route = ROUTE_MAP[url.pathname];
  if (!route) {
    return jsonResponse(404, { error: "not_found" }, baseHeaders);
  }
  if (request.method !== route.method) {
    return jsonResponse(405, { error: "method_not_allowed" }, baseHeaders);
  }

  // Per-IP fixed-window rate limit (free-tier protection).
  const maxReq = Number(env.RATE_LIMIT_MAX_REQUESTS ?? "20") || 20;
  const windowMs = Number(env.RATE_LIMIT_WINDOW_MS ?? "60000") || 60000;
  const clientIp = request.headers.get("CF-Connecting-IP") ?? "local";
  if (url.pathname !== "/api/health" && !checkRateLimit(clientIp, maxReq, windowMs, Date.now())) {
    return jsonResponse(
      429,
      {
        error: "rate_limited",
        message: "Too many requests. Please wait a moment and try again.",
      },
      { ...baseHeaders, "Retry-After": String(Math.ceil(windowMs / 1000)) }
    );
  }

  if (!env.BACKEND_URL || !env.BACKEND_URL.trim()) {
    return jsonResponse(
      503,
      {
        error: "backend_unconfigured",
        message: "Experimental free-tier inference host is currently resting.",
      },
      baseHeaders
    );
  }

  const maxBytes = Number(env.MAX_BODY_BYTES ?? "32768") || 32768;
  let bodyText: string | undefined;
  if (request.method === "POST") {
    const contentLen = request.headers.get("Content-Length");
    if (contentLen && Number(contentLen) > maxBytes) {
      return jsonResponse(413, { error: "payload_too_large" }, baseHeaders);
    }
    bodyText = await request.text();
    if (new TextEncoder().encode(bodyText).byteLength > maxBytes) {
      return jsonResponse(413, { error: "payload_too_large" }, baseHeaders);
    }
  }

  const upstreamHeaders: Record<string, string> = {
    Accept: url.pathname === "/api/chat/stream" ? "text/event-stream" : "application/json",
  };
  if (request.method === "POST") {
    upstreamHeaders["Content-Type"] = "application/json";
  }
  const reqId = request.headers.get("X-Request-ID");
  if (reqId) {
    upstreamHeaders["X-Request-ID"] = reqId;
  }
  // Inject shared backend secret server-side (never exposed to browser clients!).
  if (env.PIXIR_BACKEND_SECRET) {
    upstreamHeaders["X-PIXIR-Backend-Secret"] = env.PIXIR_BACKEND_SECRET;
  }

  const backendTarget = env.BACKEND_URL.replace(/\/+$/, "") + route.backendPath;
  try {
    const upstream = await fetchImpl(backendTarget, {
      method: request.method,
      headers: upstreamHeaders,
      body: bodyText,
    });

    const respHeaders = new Headers(baseHeaders);
    const contentType = upstream.headers.get("Content-Type");
    if (contentType) respHeaders.set("Content-Type", contentType);
    const upReqId = upstream.headers.get("X-Request-ID");
    if (upReqId) respHeaders.set("X-Request-ID", upReqId);
    if (url.pathname === "/api/chat/stream") {
      respHeaders.set("Cache-Control", "no-cache, no-transform");
    }

    return new Response(upstream.body, {
      status: upstream.status,
      headers: respHeaders,
    });
  } catch {
    return jsonResponse(
      503,
      {
        error: "service_unavailable",
        message: "Experimental free-tier inference host is currently resting.",
      },
      baseHeaders
    );
  }
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  },
};
