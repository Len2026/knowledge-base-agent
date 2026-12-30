import { expect, it, vi, afterEach } from "vitest";
import { safeSource } from "../../src/api/scope";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});
it("restricts source navigation", () => {
  expect(safeSource("https://docs.example.org/test?q=1")).toBe(true);
  for (const value of [
    "file:///tmp/x",
    "https://u@example.org/x",
    "http://example.org/",
    "https://127.0.0.1/a",
    "https://test.local/",
    "https://a.example.org/a?%74oken=x",
    "https://example.org/%0a",
    "https://example.org:8080/test",
  ])
    expect(safeSource(value)).toBe(false);
});
it("rejects v1, direct answers, local tools and unapproved web requests", async () => {
  vi.resetModules();
  vi.stubGlobal("window", { location: { search: "?scope=web" } });
  const { protocol } = await import("../../src/stream/protocol");
  const { deliver } = await import("../../src/stream/transport");
  const sid = crypto.randomUUID(),
    rid = crypto.randomUUID();
  const first = {
    session_id: sid,
    request_id: rid,
    v: 2,
    seq: 1,
    replayed: false,
    turn_no: 1,
  };
  expect(() =>
    protocol(sid, rid, vi.fn())("start", { ...first, v: 1 }),
  ).toThrow();
  for (const [name, data] of [
    ["delta", { text: "bad" }],
    ["tool_start", { name: "knowledge_search" }],
  ] as const) {
    const process = protocol(sid, rid, vi.fn());
    process("start", first);
    expect(() =>
      process(name, {
        session_id: sid,
        request_id: rid,
        v: 2,
        seq: 2,
        ...data,
      }),
    ).toThrow();
  }
  const send = vi.fn();
  vi.stubGlobal("fetch", send);
  await expect(
    deliver(
      { sid, rid, query: "example", approved: true },
      new AbortController(),
      vi.fn(),
    ),
  ).rejects.toThrow();
  expect(send).not.toHaveBeenCalled();
});
