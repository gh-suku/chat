/**
 * Typed API client for PIXIR Worker / FastAPI endpoints (Phase 8 · Day 38).
 */

import { createSSEParser } from "./sse.js";

export class PixirApiError extends Error {
  /**
   * @param {string} message
   * @param {number} status
   * @param {string} code
   */
  constructor(message, status, code) {
    super(message);
    this.name = "PixirApiError";
    this.status = status;
    this.code = code;
  }
}

export async function fetchHealth(apiBase = "/api", fetchImpl = fetch) {
  const res = await fetchImpl(`${apiBase.replace(/\/+$/, "")}/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new PixirApiError("Health check failed", res.status, "health_error");
  }
  return res.json();
}

/**
 * Stream chat tokens & citations via SSE, supporting AbortController stop.
 */
export async function streamChat(
  { apiBase = "/api", prompt, webSearch = false, signal, onSources, onToken, onDone },
  fetchImpl = fetch
) {
  let response;
  try {
    response = await fetchImpl(`${apiBase.replace(/\/+$/, "")}/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify({
        prompt,
        web_search: Boolean(webSearch),
        format_chat: true,
        max_new_tokens: 128,
        temperature: 0.0,
        repetition_penalty: 1.15,
        penalize_prompt: false,
      }),
      signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    throw new PixirApiError(
      "Could not reach the free-tier inference server. It may be resting.",
      503,
      "network_error"
    );
  }

  if (response.status === 429) {
    throw new PixirApiError(
      "Rate limit reached on free tier. Please wait a moment and retry.",
      429,
      "rate_limited"
    );
  }
  if (response.status === 503) {
    throw new PixirApiError(
      "Experimental free-tier inference is currently resting. Try again shortly.",
      503,
      "service_unavailable"
    );
  }
  if (!response.ok || !response.body) {
    throw new PixirApiError(`Request failed (HTTP ${response.status}).`, response.status, "http_error");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = createSSEParser();
  let sawDone = false;

  const dispatch = (evt) => {
    if (evt.event === "sources" && onSources) {
      onSources(Array.isArray(evt.data) ? evt.data : []);
    } else if (evt.event === "token" && onToken) {
      const text = typeof evt.data === "object" && evt.data ? String(evt.data.text ?? "") : String(evt.data ?? "");
      if (text) onToken(text);
    } else if (evt.event === "error") {
      const msg =
        typeof evt.data === "object" && evt.data && evt.data.message
          ? String(evt.data.message)
          : "Generation stopped due to a server error.";
      throw new PixirApiError(msg, 503, "stream_error");
    } else if (evt.event === "done") {
      sawDone = true;
      if (onDone) onDone(evt.data);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, { stream: true });
      for (const evt of parser.push(chunk)) {
        dispatch(evt);
      }
    }
    const tail = decoder.decode();
    for (const evt of [...parser.push(tail), ...parser.flush()]) {
      dispatch(evt);
    }
    if (!sawDone && onDone) {
      onDone({ truncated: true });
    }
  } finally {
    reader.releaseLock();
  }
}
