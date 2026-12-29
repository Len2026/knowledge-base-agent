import { citation, illustrations } from "../fixtures/citations";
import { it, expect, vi, afterEach } from "vitest";
import { frames } from "../../src/stream/decode";
import { protocol } from "../../src/stream/protocol";
import { deliver } from "../../src/stream/transport";
const sid = crypto.randomUUID(),
  rid = crypto.randomUUID();
const head = (seq: number) => ({ v: 1, seq, session_id: sid, request_id: rid });
const start = { ...head(1), turn_no: 3, replayed: false };
const result = {
  session_id: sid,
  request_id: rid,
  turn_no: 3,
  answer: "当前知识库没有足够依据回答这个问题。",
  sources: [],
  user_message_id: crypto.randomUUID(),
  assistant_message_id: crypto.randomUUID(),
  user_seq: 5,
  assistant_seq: 6,
  completed_at: new Date().toISOString(),
};
const wire = (split: boolean, ...parts: string[]) =>
  new ReadableStream<Uint8Array>({
    start(c) {
      const bytes = new TextEncoder().encode(parts.join(""));
      if (split) for (const b of bytes) c.enqueue(Uint8Array.of(b));
      else c.enqueue(bytes);
      c.close();
    },
  });
afterEach(() => vi.unstubAllGlobals());
it.each([true, false])(
  "parses UTF-8, heartbeat and multiple frames split=%s",
  async (split) => {
    const alive = vi.fn(),
      out = [];
    for await (const p of frames(
      wire(
        split,
        ": ping\r\n\r\n",
        'event: delta\ndata: {"text":"字🙂\\n\\nevent: error"}\n\n'.repeat(2),
      ),
      alive,
    ))
      out.push(p);
    expect(out).toHaveLength(2);
    expect(alive).toHaveBeenCalledOnce();
    expect(out[0].body).toEqual({ text: "字🙂\n\nevent: error" });
  },
);
it.each(["hits", "no_evidence"])("handles abstention with %s", (outcome) => {
  const run = protocol(sid, rid, vi.fn());
  run("start", start);
  run("tool_start", { ...head(2), name: "knowledge_search" });
  run("tool_end", { ...head(3), name: "knowledge_search", outcome });
  run("delta", { ...head(4), text: result.answer });
  expect(run("completed", { ...head(5), result })).toEqual({
    result,
    replayed: false,
  });
  expect(() => run("completed", { ...head(6), result })).toThrow();
});
it("replay needs no deltas", () => {
  const run = protocol(sid, rid, vi.fn());
  run("start", { ...start, replayed: true });
  expect(run("completed", { ...head(2), result })).toEqual({
    result,
    replayed: true,
  });
});
it.each([
  { seq: 2 },
  { request_id: crypto.randomUUID() },
  { v: 2 },
  { extra: "x" },
  { session_id: crypto.randomUUID() },
])("rejects identity and schema mismatches %j", (change) => {
  expect(() =>
    protocol(sid, rid, vi.fn())("start", { ...start, ...change }),
  ).toThrow();
});
it.each([
  "tail",
  "no terminal",
  "bad sequence",
  "mixed result",
  "long",
  "missing end",
])("fails closed on %s", async (reason) => {
  const first = "event: start\ndata: " + JSON.stringify(start) + "\n\n";
  const tail =
    reason === "tail"
      ? "event: delta\n"
      : reason === "no terminal"
        ? ""
        : reason === "missing end"
          ? "event: tool_start\ndata: " +
            JSON.stringify({ ...head(2), name: "knowledge_search" }) +
            "\n\n"
          : "";
  const delta =
    "event: delta\ndata: " +
    JSON.stringify({
      ...head(reason === "bad sequence" ? 3 : 2),
      text: reason === "long" ? "x".repeat(129) : "x",
    }) +
    "\n\n";
  const end =
    "event: completed\ndata: " +
    JSON.stringify({ ...head(3), result }) +
    "\n\n";
  const mock = vi
    .fn()
    .mockResolvedValue(
      new Response(
        wire(
          true,
          first,
          tail,
          ...(["tail", "no terminal"].includes(reason) ? [] : [delta, end]),
        ),
        { headers: { "Content-Type": "text/event-stream; charset=utf-8" } },
      ),
    );
  vi.stubGlobal("fetch", mock);
  await expect(
    deliver(
      { sid, rid, query: "合成", approved: true },
      new AbortController(),
      vi.fn(),
    ),
  ).rejects.toThrow();
  expect(mock).toHaveBeenCalledOnce();
});
it("accepts error with no tool_end and no text", () => {
  const notify = vi.fn(),
    run = protocol(sid, rid, notify);
  run("start", start);
  run("tool_start", { ...head(2), name: "knowledge_search" });
  const error = {
    code: "CHAT_TIMEOUT",
    message: "超时",
    request_id: rid,
    cause_code: null,
    next_action: "check_request",
  };
  expect(run("error", { ...head(3), http_status: 504, error })).toEqual({
    status: 504,
    detail: error,
  });
  expect(notify.mock.calls.every(([p]) => !p.text)).toBe(true);
});

function completeCited(answer: string, sources = [citation]) {
  const run = protocol(sid, rid, vi.fn());
  run("start", start);
  run("tool_start", { ...head(2), name: "knowledge_search" });
  run("tool_end", { ...head(3), name: "knowledge_search", outcome: "hits" });
  run("delta", { ...head(4), text: answer });
  return run("completed", {
    ...head(5),
    result: { ...result, answer, sources },
  });
}

it.each(illustrations)(
  "accepts completed with a literal marker in $name",
  ({ body }) => {
    expect(completeCited(body)).toEqual({
      result: { ...result, answer: body, sources: [citation] },
      replayed: false,
    });
  },
);
it("still rejects a missing prose source and an extra snapshot", () => {
  expect(() => completeCited("结论 [S1]，另见 [S2]")).toThrow();
  expect(() => completeCited("正文没有引用，只有示例 `[S1]`")).toThrow();
});
