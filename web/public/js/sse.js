/**
 * Resilient Server-Sent Events (SSE) parser handling split TCP chunks (Phase 8 · Day 38).
 */

/**
 * Create an incremental SSE frame parser.
 * @returns {{ push: (chunk: string) => Array<{event: string, data: unknown}>, flush: () => Array<{event: string, data: unknown}> }}
 */
export function createSSEParser() {
  let buffer = "";

  function parseBlock(block) {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return null;
    const rawData = dataLines.join("\n");
    try {
      return { event: eventName, data: JSON.parse(rawData) };
    } catch {
      return { event: eventName, data: rawData };
    }
  }

  function drain(flushRemainder) {
    const events = [];
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    if (flushRemainder) {
      buffer = "";
      for (const part of parts) {
        const parsed = parseBlock(part);
        if (parsed) events.push(parsed);
      }
    } else {
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        const parsed = parseBlock(part);
        if (parsed) events.push(parsed);
      }
    }
    return events;
  }

  return {
    push(chunk) {
      if (!chunk) return [];
      buffer += chunk;
      return drain(false);
    },
    flush() {
      if (!buffer.trim()) {
        buffer = "";
        return [];
      }
      return drain(true);
    },
  };
}
