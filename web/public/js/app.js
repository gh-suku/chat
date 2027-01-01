/**
 * Browser controller wiring PIXIR Chat UI state, streaming, history, and accessibility.
 */

import { fetchHealth, PixirApiError, streamChat } from "./api.js";
import {
  createConversation,
  deriveTitle,
  loadHistory,
  prepareRegenerate,
  saveHistory,
} from "./history.js";
import { renderSafeMarkdown, renderSourcesHtml } from "./markdown.js";

const API_BASE = window.PIXIR_API_BASE || "/api";

const els = {
  sidebar: document.getElementById("sidebar"),
  backdrop: document.getElementById("sidebar-backdrop"),
  openSidebar: document.getElementById("open-sidebar-btn"),
  closeSidebar: document.getElementById("close-sidebar-btn"),
  newChat: document.getElementById("new-chat-btn"),
  historyList: document.getElementById("history-list"),
  title: document.getElementById("conversation-title"),
  statusPill: document.getElementById("status-pill"),
  statusText: document.getElementById("status-text"),
  errorBanner: document.getElementById("error-banner"),
  errorMessage: document.getElementById("error-message"),
  retryBtn: document.getElementById("retry-btn"),
  dismissError: document.getElementById("dismiss-error-btn"),
  messageList: document.getElementById("message-list"),
  emptyState: document.getElementById("empty-state"),
  composerForm: document.getElementById("composer-form"),
  promptInput: document.getElementById("prompt-input"),
  webToggle: document.getElementById("web-search-toggle"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  toast: document.getElementById("toast"),
};

let state = loadHistory(window.localStorage);
let activeController = null;
let isStreaming = false;
let lastDraft = "";
let toastTimer = null;

function ensureActiveConversation() {
  let conv = state.conversations.find((c) => c.id === state.activeId);
  if (!conv) {
    conv = createConversation();
    state.conversations.unshift(conv);
    state.activeId = conv.id;
    saveHistory(window.localStorage, state);
  }
  return conv;
}

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 1800);
}

function setError(msg) {
  if (!msg) {
    els.errorBanner.hidden = true;
    els.errorMessage.textContent = "";
    return;
  }
  els.errorMessage.textContent = msg;
  els.errorBanner.hidden = false;
}

function setStreamingUI(streaming) {
  isStreaming = streaming;
  els.stopBtn.hidden = !streaming;
  els.sendBtn.hidden = streaming;
  els.sendBtn.disabled = streaming || !els.promptInput.value.trim();
  els.promptInput.disabled = streaming;
}

function toggleSidebar(open) {
  els.sidebar.classList.toggle("open", open);
  els.backdrop.hidden = !open;
  els.openSidebar.setAttribute("aria-expanded", String(open));
}

function renderHistoryList() {
  els.historyList.innerHTML = "";
  for (const conv of state.conversations) {
    const li = document.createElement("li");
    li.className = `history-item${conv.id === state.activeId ? " active" : ""}`;

    const sel = document.createElement("button");
    sel.type = "button";
    sel.className = "history-select-btn";
    sel.textContent = conv.title || "New conversation";
    sel.addEventListener("click", () => {
      if (isStreaming) return;
      state.activeId = conv.id;
      saveHistory(window.localStorage, state);
      setError("");
      renderAll();
      toggleSidebar(false);
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "history-delete-btn";
    del.setAttribute("aria-label", `Delete ${conv.title}`);
    del.textContent = "✕";
    del.addEventListener("click", () => {
      if (isStreaming) return;
      state.conversations = state.conversations.filter((c) => c.id !== conv.id);
      if (state.activeId === conv.id) {
        state.activeId = state.conversations[0]?.id ?? null;
      }
      saveHistory(window.localStorage, state);
      renderAll();
    });

    li.append(sel, del);
    els.historyList.append(li);
  }
}

function renderMessages() {
  const conv = state.conversations.find((c) => c.id === state.activeId);
  els.title.textContent = conv?.title || "New conversation";
  els.messageList.innerHTML = "";

  if (!conv || conv.messages.length === 0) {
    els.messageList.append(els.emptyState);
    els.emptyState.hidden = false;
    return;
  }

  conv.messages.forEach((msg, idx) => {
    const wrap = document.createElement("article");
    wrap.className = `msg msg-${msg.role}`;

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    if (msg.role === "user") {
      bubble.textContent = msg.content;
    } else {
      bubble.innerHTML = msg.content
        ? renderSafeMarkdown(msg.content)
        : "<em>Thinking…</em>";
    }
    wrap.append(bubble);

    if (msg.role === "assistant") {
      const sourcesHtml = renderSourcesHtml(msg.sources || []);
      if (sourcesHtml) {
        const srcWrap = document.createElement("div");
        srcWrap.innerHTML = sourcesHtml;
        wrap.append(...srcWrap.childNodes);
      }

      if (!isStreaming || idx < conv.messages.length - 1) {
        const actions = document.createElement("div");
        actions.className = "msg-actions";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "action-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(msg.content || "");
            showToast("Copied response");
          } catch {
            showToast("Copy unavailable");
          }
        });
        actions.append(copyBtn);

        if (idx === conv.messages.length - 1) {
          const regenBtn = document.createElement("button");
          regenBtn.type = "button";
          regenBtn.className = "action-btn";
          regenBtn.textContent = "Regenerate";
          regenBtn.addEventListener("click", () => {
            if (isStreaming) return;
            const prevPrompt = prepareRegenerate(conv);
            if (prevPrompt) {
              saveHistory(window.localStorage, state);
              sendPrompt(prevPrompt, true);
            }
          });
          actions.append(regenBtn);
        }
        wrap.append(actions);
      }
    }

    els.messageList.append(wrap);
  });
  els.messageList.scrollTop = els.messageList.scrollHeight;
}

function renderAll() {
  renderHistoryList();
  renderMessages();
}

async function sendPrompt(rawPrompt, isRegenerate = false) {
  const prompt = rawPrompt.trim();
  if (!prompt || isStreaming) return;

  setError("");
  lastDraft = prompt;
  const conv = ensureActiveConversation();
  if (!isRegenerate) {
    if (conv.messages.length === 0) {
      conv.title = deriveTitle(prompt);
    }
    conv.messages.push({ role: "user", content: prompt });
    els.promptInput.value = "";
  }
  const assistantMsg = { role: "assistant", content: "", sources: [] };
  conv.messages.push(assistantMsg);
  conv.updatedAt = new Date().toISOString();
  saveHistory(window.localStorage, state);

  activeController = new AbortController();
  setStreamingUI(true);
  renderAll();

  try {
    await streamChat({
      apiBase: API_BASE,
      prompt,
      webSearch: els.webToggle.checked,
      signal: activeController.signal,
      onSources(sources) {
        assistantMsg.sources = sources;
        renderMessages();
      },
      onToken(chunk) {
        assistantMsg.content += chunk;
        renderMessages();
      },
      onDone() {
        saveHistory(window.localStorage, state);
      },
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (!assistantMsg.content) assistantMsg.content = "[Stopped]";
    } else {
      const message =
        err instanceof PixirApiError
          ? err.message
          : "Something went wrong while contacting PIXIR.";
      setError(message);
      if (!assistantMsg.content) {
        conv.messages.pop();
        els.promptInput.value = lastDraft;
      }
    }
  } finally {
    activeController = null;
    saveHistory(window.localStorage, state);
    setStreamingUI(false);
    renderAll();
    els.promptInput.focus();
  }
}

async function refreshHealth() {
  try {
    const info = await fetchHealth(API_BASE);
    if (info && info.ready) {
      els.statusPill.classList.add("ready");
      els.statusText.textContent = `PIXIR ${info.version || "v0.2"} · Free Tier`;
    } else {
      els.statusPill.classList.remove("ready");
      els.statusText.textContent = "Inference resting · Free Tier";
    }
  } catch {
    els.statusPill.classList.remove("ready");
    els.statusText.textContent = "Experimental 4.18M SLM · Offline";
  }
}

els.openSidebar.addEventListener("click", () => toggleSidebar(true));
els.closeSidebar.addEventListener("click", () => toggleSidebar(false));
els.backdrop.addEventListener("click", () => toggleSidebar(false));

els.newChat.addEventListener("click", () => {
  if (isStreaming) return;
  const conv = createConversation();
  state.conversations.unshift(conv);
  state.activeId = conv.id;
  saveHistory(window.localStorage, state);
  setError("");
  renderAll();
  toggleSidebar(false);
  els.promptInput.focus();
});

els.promptInput.addEventListener("input", () => {
  els.sendBtn.disabled = isStreaming || !els.promptInput.value.trim();
});

els.promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!isStreaming && els.promptInput.value.trim()) {
      sendPrompt(els.promptInput.value);
    }
  }
});

els.composerForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendPrompt(els.promptInput.value);
});

els.stopBtn.addEventListener("click", () => {
  if (activeController) activeController.abort();
});

els.retryBtn.addEventListener("click", () => {
  if (lastDraft && !isStreaming) sendPrompt(lastDraft);
});

els.dismissError.addEventListener("click", () => setError(""));

document.querySelectorAll(".chip-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const prompt = btn.getAttribute("data-prompt") || "";
    els.promptInput.value = prompt;
    els.sendBtn.disabled = isStreaming || !prompt.trim();
    els.promptInput.focus();
  });
});

renderAll();
refreshHealth();
