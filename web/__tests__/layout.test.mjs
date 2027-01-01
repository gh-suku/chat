import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const WEB_ROOT = path.resolve(import.meta.dirname, "..");

test("index.html and styles.css meet accessibility, CSP, honest banner, and mobile layout checks", () => {
  const html = fs.readFileSync(path.join(WEB_ROOT, "public/index.html"), "utf-8");
  const css = fs.readFileSync(path.join(WEB_ROOT, "public/styles.css"), "utf-8");

  assert.ok(html.includes('http-equiv="Content-Security-Policy"'));
  assert.ok(html.includes('aria-live="polite"'));
  assert.ok(html.includes('role="alert"'));
  assert.ok(html.includes('aria-controls="sidebar"'));
  assert.ok(html.includes("Experimental 4.18M SLM"));
  assert.ok(html.includes("Free Tier"));
  assert.ok(html.includes("Web-Assisted"));
  assert.ok(html.includes('id="stop-btn"'));
  assert.ok(html.includes('id="new-chat-btn"'));
  assert.ok(!/onclick\s*=/i.test(html));

  assert.ok(css.includes("@media (max-width: 768px)"));
  assert.ok(css.includes("overflow-x: hidden"));
  assert.ok(css.includes("prefers-color-scheme: dark"));
  // Regression guard: elements using display:flex (e.g., .error-banner) must stay hidden when [hidden] is set.
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.ok(css.includes("flex-shrink: 0"));

  const headersFile = fs.readFileSync(path.join(WEB_ROOT, "public/_headers"), "utf-8");
  assert.ok(headersFile.includes("Content-Security-Policy:"));
  assert.ok(headersFile.includes("X-Content-Type-Options: nosniff"));
  assert.ok(headersFile.includes("Referrer-Policy: strict-origin-when-cross-origin"));
  assert.ok(headersFile.includes("X-Frame-Options: DENY"));
  assert.ok(headersFile.includes("Strict-Transport-Security:"));
  assert.ok(!headersFile.includes("unsafe-inline"));
});
