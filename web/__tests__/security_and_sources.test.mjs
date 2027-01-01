import test from "node:test";
import assert from "node:assert/strict";
import { renderSafeMarkdown, renderSourcesHtml, sanitizeUrl } from "../public/js/markdown.js";

test("XSS payloads in Markdown/HTML are escaped and javascript/data URLs neutralized", () => {
  const malicious =
    '<script>alert(1)</script> <img src=x onerror="alert(2)"> ' +
    "[click](javascript:alert(3)) [data](data:text/html,<script>evil</script>) " +
    "[safe](https://example.org/doc) **bold** *italic* `code`";

  const html = renderSafeMarkdown(malicious);
  assert.ok(!html.includes("<script>"));
  assert.ok(!html.includes("<img "));
  assert.ok(!html.includes('href="javascript:'));
  assert.ok(!html.includes('href="data:'));
  assert.ok(html.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
  assert.ok(html.includes('href="https://example.org/doc" target="_blank" rel="noopener noreferrer"'));
  assert.ok(html.includes("<strong>bold</strong>"));
  assert.ok(html.includes("<em>italic</em>"));
  assert.ok(html.includes("<code>code</code>"));

  assert.equal(sanitizeUrl("javascript:alert(1)"), null);
  assert.equal(sanitizeUrl("vbscript:msgbox(1)"), null);
  assert.equal(sanitizeUrl("https://pixir.in/path"), "https://pixir.in/path");
});

test("renderSourcesHtml drops unsafe URLs and enforces rel=noopener noreferrer", () => {
  const html = renderSourcesHtml([
    { id: 1, title: "<b>Solar</b>", url: "https://example.org/solar", snippet: "Clean <script>" },
    { id: 2, title: "Evil", url: "javascript:alert(1)", snippet: "nope" },
  ]);
  assert.ok(html.includes("<details class=\"sources-panel\">"));
  assert.ok(html.includes("Sources (1)"));
  assert.ok(html.includes('rel="noopener noreferrer"'));
  assert.ok(html.includes("&lt;b&gt;Solar&lt;/b&gt;"));
  assert.ok(html.includes("Clean &lt;script&gt;"));
  assert.ok(!html.includes("Evil"));
});
