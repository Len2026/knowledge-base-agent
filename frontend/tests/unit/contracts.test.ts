import { it, expect } from "vitest";
import * as c from "../../src/api/contracts";
it("counts Unicode scalars and strips Python boundary spaces", () => {
  expect(c.valid("　" + "🙂".repeat(2000), 2000)).toBe(true);
  for (const s of ["a\0b", "  ", "🙂".repeat(2001), "\ud800"])
    expect(c.valid(s, 2000)).toBe(false);
});
it("rejects unknown fields and noncanonical IDs", () => {
  expect(
    c.ready.safeParse({
      sessions_ready: true,
      chat_ready: true,
      code: null,
      user: 1,
    }).success,
  ).toBe(false);
  expect(
    c.id.safeParse(crypto.randomUUID().toUpperCase().replace(/^./, "A"))
      .success,
  ).toBe(false);
});
it("rejects false terminal states", () => {
  expect(
    c.status.safeParse({
      request_id: crypto.randomUUID(),
      status: "COMPLETED",
      turn_no: 1,
      result: null,
      error_code: null,
    }).success,
  ).toBe(false);
});

it("history tolerates failed turns but never accepts half a pair or a mixed identity", () => {
  const pair = (n: number) => {
    const request_id = crypto.randomUUID();
    return ["user", "assistant"].map((role, i) => ({
      message_id: crypto.randomUUID(),
      turn_no: n,
      request_id,
      role,
      seq: n * 2 - 1 + i,
      content: "模拟",
      sources: [],
      created_at: new Date().toISOString(),
    }));
  };
  const a = pair(2),
    b = pair(5);
  const valid = (items: unknown[]) =>
    c.history.safeParse({ items, next_before_turn: 2 }).success;
  expect(valid([...a, ...b])).toBe(true);
  expect(valid([...a, b[0]])).toBe(false);
  expect(valid([a[0], b[1]])).toBe(false);
});
it("source rejects malformed coordinates without throwing on conversion", () => {
  const s = {
    document_id: crypto.randomUUID(),
    ref: "S1",
    chunk_id: "a".repeat(64),
    content_sha256: "b".repeat(64),
    build_id: "a".repeat(32),
    file_name: "x",
    section: "",
    start_line: "1",
    end_line: "2",
    start_char: "9007199254740992",
    end_char: "9007199254740993",
    excerpt: "字",
    attempt_count: "1",
  };
  expect(c.source.safeParse(s).success).toBe(true);
  expect(c.source.safeParse({ ...s, start_line: "a" }).success).toBe(false);
});
