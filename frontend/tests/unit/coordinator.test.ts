// @vitest-environment jsdom
import { it, vi, expect, beforeEach, afterEach } from "vitest";
import {
  useChat,
  availability,
  restore,
  draft,
  propose,
  confirmOnce,
  check,
} from "../../src/chat/coordinator";
const sid = crypto.randomUUID(),
  ready = { sessions_ready: true, chat_ready: true, code: null };
const get = () => useChat.getState().turns[sid];
const failed = () =>
  Response.json({
    request_id: get().rid,
    turn_no: 1,
    status: "FAILED",
    error_code: "INTERRUPTED",
    result: null,
  });
beforeEach(() => {
  useChat.setState({ turns: {}, drafts: {} });
  sessionStorage.clear();
  availability(ready, () => {});
  draft(sid, " 未提交的问题 ");
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
it("consumes one consent, stores keys only, queries original key after disconnect", async () => {
  const mock = vi
    .fn()
    .mockImplementationOnce(() => {
      expect(restore()[sid].rid).toBe(get().rid);
      expect(JSON.stringify(sessionStorage)).not.toContain("未提交");
      throw Error();
    })
    .mockImplementationOnce(failed);
  vi.stubGlobal("fetch", mock);
  const proposal = propose(sid)!;
  await Promise.all([confirmOnce(proposal), confirmOnce(proposal)]);
  expect(mock.mock.calls.map((c) => c[1].method)).toEqual(["POST", "GET"]);
  expect(mock.mock.calls[1][0]).toBe(
    "/api/v1/sessions/" + sid + "/requests/" + get().rid,
  );
  expect(get().phase).toBe("failed");
  expect(restore()).toEqual({});
  await confirmOnce(proposal);
  expect(mock).toHaveBeenCalledTimes(2);
});
it("isolates sessions and does not queue a third", async () => {
  const other = crypto.randomUUID(),
    third = crypto.randomUUID();
  draft(other, "第二");
  draft(third, "第三");
  vi.stubGlobal(
    "fetch",
    vi.fn().mockImplementation(() =>
      Response.json(
        {
          error: {
            code: "CHAT_BUSY",
            request_id: null,
            cause_code: null,
            message: "busy",
            next_action: "retry_same",
          },
        },
        { status: 429 },
      ),
    ),
  );
  const a = confirmOnce(propose(sid)!),
    b = confirmOnce(propose(other)!);
  expect(propose(sid)).toBeUndefined();
  expect(propose(third)).toBeUndefined();
  await Promise.all([a, b]);
  expect(fetch).toHaveBeenCalledTimes(2);
  expect(propose(sid, true)?.reuse).toEqual(get().rid);
});
it("rejects stale drafts and closed gates", async () => {
  const p = propose(sid)!;
  draft(sid, "另一题");
  vi.stubGlobal("fetch", vi.fn());
  await confirmOnce(p);
  availability({ ...ready, chat_ready: false }, () => {});
  expect(propose(sid)).toBeUndefined();
  expect(fetch).not.toHaveBeenCalled();
});
it("checks processing then restores saved result, never POSTs", async () => {
  vi.useFakeTimers();
  const rid = crypto.randomUUID();
  useChat.setState({ turns: { [sid]: { sid, rid, phase: "paused" } } });
  const row = {
    request_id: rid,
    turn_no: 1,
    status: "PROCESSING",
    result: null,
    error_code: null,
  };
  const result = {
    request_id: rid,
    session_id: sid,
    turn_no: 1,
    user_message_id: crypto.randomUUID(),
    assistant_message_id: crypto.randomUUID(),
    user_seq: 1,
    assistant_seq: 2,
    answer: "已提交",
    sources: [],
    completed_at: new Date().toISOString(),
  };
  const mock = vi
    .fn()
    .mockResolvedValueOnce(Response.json(row))
    .mockResolvedValueOnce(
      Response.json({ ...row, status: "COMPLETED", result }),
    );
  vi.stubGlobal("fetch", mock);
  await check(sid);
  await vi.advanceTimersByTimeAsync(1050);
  expect(get().result).toEqual(result);
  expect(mock.mock.calls.map((c) => c[1].method)).toEqual(["GET", "GET"]);
});
it.each([true, false])(
  "verifies missing request and session before allowing reuse, original=%s",
  async (hasText) => {
    vi.useFakeTimers();
    const rid = crypto.randomUUID();
    useChat.setState({
      turns: {
        [sid]: {
          sid,
          rid,
          phase: "paused",
          query: hasText ? "原题" : undefined,
        },
      },
    });
    const mock = vi.fn((path: string) =>
      path.includes("/requests/")
        ? Response.json(
            {
              error: {
                code: "REQUEST_NOT_FOUND",
                message: "missing",
                request_id: rid,
                cause_code: null,
                next_action: "fix_input",
              },
            },
            { status: 404 },
          )
        : Response.json({
            session_id: sid,
            title: "合成",
            created_at: new Date().toISOString(),
          }),
    );
    vi.stubGlobal("fetch", mock);
    await check(sid);
    await vi.advanceTimersByTimeAsync(7500);
    expect(mock).toHaveBeenCalledTimes(8);
    expect(get().phase).toBe(hasText ? "retry" : "missing");
    expect(propose(sid, true)?.reuse).toBe(hasText ? rid : undefined);
  },
);
