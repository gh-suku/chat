/**
 * XSS-proof Markdown & citation renderer (Phase 8 · Day 40).
 * Escapes ALL raw HTML first, allows only http/https links, and adds
 * target="_blank" rel="noopener noreferrer" to every rendered link.
 */

const HTML_ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(raw) {
  return String(raw ?? "").replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

/**
 * Validate external URL scheme (allows http: and https: only).
 * @param {string} rawUrl
 * @returns {string | null}
 */
export function sanitizeUrl(rawUrl) {
  if (typeof rawUrl !== "string") return null;
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return parsed.href;
  } catch {
    return null;
  }
}

/**
 * Render inline markdown on already-escaped text.
 * @param {string} escaped
 */
function renderInline(escaped) {
  // Inline code first so code spans aren't altered by bold/italic/link rules.
  const codeTokens = [];
  let text = escaped.replace(/`([^`\n]+)`/g, (_m, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  // Safe links [label](url) — strictly allow http/https only.
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_m, label, rawHref) => {
    const unescapedHref = rawHref
      .replace(/&amp;/g, "&")
      .replace(/&#39;/g, "'")
      .replace(/&quot;/g, '"');
    const safe = sanitizeUrl(unescapedHref);
    if (!safe) return label;
    return `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  return text.replace(/\u0000CODE(\d+)\u0000/g, (_m, idx) => codeTokens[Number(idx)] ?? "");
}

/**
 * Convert untrusted Markdown/text into sanitized HTML safe for innerHTML.
 * @param {string} markdown
 * @returns {string}
 */
export function renderSafeMarkdown(markdown) {
  const escaped = escapeHtml(markdown);
  const segments = escaped.split(/```([\s\S]*?)```/g);
  const out = [];
  for (let i = 0; i < segments.length; i += 1) {
    if (i % 2 === 1) {
      const codeBody = segments[i].replace(/^[a-zA-Z0-9_-]+\n/, "");
      out.push(`<pre><code>${codeBody}</code></pre>`);
    } else if (segments[i]) {
      const rendered = renderInline(segments[i]).replace(/\r?\n/g, "<br>");
      out.push(rendered);
    }
  }
  return out.join("");
}

/**
 * Render safe collapsible HTML for retrieved citation sources.
 * @param {Array<{id?: number, title?: string, url?: string, snippet?: string}>} sources
 * @returns {string}
 */
export function renderSourcesHtml(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return "";
  const items = [];
  for (let i = 0; i < sources.length; i += 1) {
    const s = sources[i] ?? {};
    const safeUrl = sanitizeUrl(String(s.url ?? ""));
    if (!safeUrl) continue;
    const title = escapeHtml(s.title || safeUrl);
    const snippet = escapeHtml(s.snippet || "");
    items.push(
      `<li><a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">${title}</a>` +
        (snippet ? `<p class="source-snippet">${snippet}</p>` : "") +
        `</li>`
    );
  }
  if (items.length === 0) return "";
  return (
    `<details class="sources-panel">` +
    `<summary>Sources (${items.length})</summary>` +
    `<ol class="sources-list">${items.join("")}</ol>` +
    `</details>`
  );
}
