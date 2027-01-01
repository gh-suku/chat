import test from "node:test";
import assert from "node:assert/strict";
import { createSSEParser } from "../public/js/sse.js";
import { PixirApiError, streamChat } from "../public/js/api.js";

function makeChunkedStream(chunks) {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const ch of chunks) controller.enqueue(enc.encode(ch));
      controller.close();
    },
  });
}

test("SSE parser reassembles arbitrarily split TCP chunks", () => {
  const parser = createSSEParser();
  const out = [
    ...parser.push("event: sou"),
    ...parser.push('rces\ndata: [{"id":1,"url":"https://a.org"}]\n'),
    ...parser.push("\nevent: token\nda"),
    ...parser.push('ta: {"text":"Hello "}\n\nevent: tok'),
    ...parser.push('en\ndata: {"text":"world"}\n\nevent: done\ndata: {"chunks":2}\n\n'),
    ...parser.flush(),
  ];
  assert.equal(out.length, 4);
  assert.equal(out[0].event, "sources");
  assert.equal(out[1].data.text, "Hello ");
  assert.equal(out[2].data.text, "world");
  assert.equal(out[3].event, "done");
});

test("streamChat sends web_search flag, streams chunks, and handles 503/429/Abort", async () => {
  let seenBody = null;
  const events = [];
  const mockOk = async (_url, init) => {
    seenBody = JSON.parse(init.body);
    return new Response(
      makeChunkedStream([
        'event: sources\ndata: [{"id":1,"title":"T","url":"https://e.org","snippet":"S"}]\n\n',
        'event: token\ndata: {"text":"Hi "}\n\n',
        'event: token\ndata: {"text":"there"}\n\n',
        'event: done\ndata: {"chunks":2}\n\n',
      ]),
      { status: 200, headers: { "Content-Type": "text/event-stream" } }
    );
  };

  let text = "";
  let sources = [];
  let doneHit = false;
  await streamChat(
    {
      apiBase: "/api",
      prompt: "Explain solar",
      webSearch: true,
      onSources: (s) => {
        sources = s;
        events.push("sources");
      },
      onToken: (t) => {
        text += t;
        events.push("token");
      },
      onDone: () => {
        doneHit = true;
        events.push("done");
      },
    },
    mockOk
  );
  assert.equal(seenBody.web_search, true);
  assert.equal(seenBody.penalize_prompt, false);
  assert.equal(text, "Hi there");
  assert.equal(sources[0].url, "https://e.org");
  assert.equal(doneHit, true);
  assert.deepEqual(events, ["sources", "token", "token", "done"]);

  await assert.rejects(
    () =>
      streamChat(
        { prompt: "Hi" },
        async () => new Response("{}", { status: 503 })
      ),
    (err) => err instanceof PixirApiError && err.status === 503 && /resting/i.test(err.message)
  );

  await assert.rejects(
    () =>
      streamChat(
        { prompt: "Hi" },
        async () => new Response("{}", { status: 429 })
      ),
    (err) => err instanceof PixirApiError && err.status === 429
  );

  // AbortError propagates cleanly for Stop button.
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    () =>
      streamChat(
        { prompt: "Hi", signal: controller.signal },
        async (_u, init) => {
          if (init.signal.aborted) {
            const e = new Error("Aborted");
            e.name = "AbortError";
            throw e;
          }
          return new Response("");
        }
      ),
    (err) => err.name === "AbortError"
  );
});
