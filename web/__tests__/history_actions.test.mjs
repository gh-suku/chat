import test from "node:test";
import assert from "node:assert/strict";
import {
  createConversation,
  deriveTitle,
  HISTORY_STORAGE_KEY,
  loadHistory,
  prepareRegenerate,
  saveHistory,
} from "../public/js/history.js";

function makeMemoryStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    raw: map,
  };
}

test("history persists, reloads, derives titles, and recovers from corrupt JSON", () => {
  const storage = makeMemoryStorage();
  const conv = createConversation();
  conv.title = deriveTitle("Please explain how photovoltaic solar panels work in detail");
  assert.ok(conv.title.endsWith("..."));
  assert.equal(deriveTitle("   "), "New conversation");

  conv.messages.push({ role: "user", content: "Hi" });
  conv.messages.push({ role: "assistant", content: "Hello!" });
  saveHistory(storage, { activeId: conv.id, conversations: [conv] });

  const loaded = loadHistory(storage);
  assert.equal(loaded.activeId, conv.id);
  assert.equal(loaded.conversations.length, 1);
  assert.equal(loaded.conversations[0].messages[1].content, "Hello!");

  // Corrupt JSON recovery
  storage.raw.set(HISTORY_STORAGE_KEY, "{not valid json!!!");
  assert.deepEqual(loadHistory(storage).conversations, []);

  // Wrong schema version recovery
  storage.raw.set(HISTORY_STORAGE_KEY, JSON.stringify({ version: 99, conversations: [] }));
  assert.deepEqual(loadHistory(storage).conversations, []);
});

test("prepareRegenerate strips last assistant reply and returns last user prompt", () => {
  const conv = createConversation();
  conv.messages = [
    { role: "user", content: "Fix grammar: he go home" },
    { role: "assistant", content: "Old reply" },
  ];
  const prompt = prepareRegenerate(conv);
  assert.equal(prompt, "Fix grammar: he go home");
  assert.equal(conv.messages.length, 1);
  assert.equal(conv.messages[0].role, "user");
});
