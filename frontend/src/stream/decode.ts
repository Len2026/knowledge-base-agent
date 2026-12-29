export class ProtocolError extends Error {
  constructor() {
    super("无效的流式响应");
  }
}
export function ensure(ok: unknown): asserts ok {
  if (!ok) throw new ProtocolError();
}
// Read complete lines. One packet may contain several frames or part of a code point.
export async function* frames(
  stream: ReadableStream<Uint8Array>,
  alive: () => void,
) {
  const reader = stream.getReader(),
    decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "",
    lines: string[] = [],
    size = 0;
  const max = 8 * 1024 * 1024;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        ensure(!buffer && !lines.length);
        return;
      }
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end).replace(/\r$/, "");
        buffer = buffer.slice(end + 1);
        if (line) {
          size += new TextEncoder().encode(line).length;
          ensure(size <= max && lines.length < 2);
          lines.push(line);
          continue;
        }
        const [event, data] = lines;
        lines = [];
        size = 0;
        if (event === ": ping" && data === undefined) {
          alive();
          continue;
        }
        ensure(event?.startsWith("event: ") && data?.startsWith("data: "));
        const body: unknown = JSON.parse(data.slice(6));
        yield { event: event.slice(7), body };
      }
      ensure(buffer.length <= max);
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
