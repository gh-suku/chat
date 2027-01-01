/**
 * Schema-versioned localStorage conversation history store with corrupt-JSON guard (Day 39).
 */

export const HISTORY_STORAGE_KEY = "pixir_chat_history_v1";
export const HISTORY_SCHEMA_VERSION = 1;

function makeId(prefix) {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function deriveTitle(prompt) {
  const clean = String(prompt ?? "").trim().replace(/\s+/g, " ");
  if (!clean) return "New conversation";
  return clean.length > 44 ? `${clean.slice(0, 41)}...` : clean;
}

export function createConversation() {
  const now = new Date().toISOString();
  return {
    id: makeId("conv"),
    title: "New conversation",
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

/**
 * Load conversation history safely, recovering cleanly on corrupt/invalid JSON.
 * @param {{getItem: (k: string) => string | null} | null} storage
 */
export function loadHistory(storage) {
  if (!storage) return { version: HISTORY_SCHEMA_VERSION, activeId: null, conversations: [] };
  try {
    const raw = storage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return { version: HISTORY_SCHEMA_VERSION, activeId: null, conversations: [] };
    const parsed = JSON.parse(raw);
    if (
      !parsed ||
      parsed.version !== HISTORY_SCHEMA_VERSION ||
      !Array.isArray(parsed.conversations)
    ) {
      return { version: HISTORY_SCHEMA_VERSION, activeId: null, conversations: [] };
    }
    const cleanConvs = parsed.conversations.filter(
      (c) => c && typeof c.id === "string" && Array.isArray(c.messages)
    );
    const activeId =
      typeof parsed.activeId === "string" && cleanConvs.some((c) => c.id === parsed.activeId)
        ? parsed.activeId
        : cleanConvs[0]?.id ?? null;
    return {
      version: HISTORY_SCHEMA_VERSION,
      activeId,
      conversations: cleanConvs,
    };
  } catch {
    return { version: HISTORY_SCHEMA_VERSION, activeId: null, conversations: [] };
  }
}

export function saveHistory(storage, state) {
  if (!storage) return;
  try {
    storage.setItem(
      HISTORY_STORAGE_KEY,
      JSON.stringify({
        version: HISTORY_SCHEMA_VERSION,
        activeId: state.activeId,
        conversations: state.conversations,
      })
    );
  } catch {
    // Ignore storage quota errors gracefully on restricted browsers.
  }
}

export function prepareRegenerate(conversation) {
  if (!conversation || !Array.isArray(conversation.messages) || conversation.messages.length === 0) {
    return null;
  }
  const msgs = [...conversation.messages];
  if (msgs[msgs.length - 1].role === "assistant") {
    msgs.pop();
  }
  const lastUser = [...msgs].reverse().find((m) => m.role === "user");
  if (!lastUser) return null;
  conversation.messages = msgs;
  conversation.updatedAt = new Date().toISOString();
  return lastUser.content;
}
