// Loopback-only synthetic backend. No external clients or credentials.
import { createServer } from "node:http";
import { randomUUID as uuid } from "node:crypto";
const root = "/api/v1/sessions";
let sessions,
  history,
  requests,
  mode,
  posts,
  checks,
  opens,
  release,
  closed,
  created;
const session = (title) => ({
  session_id: uuid(),
  title,
  created_at: new Date().toISOString(),
});
function reset(next) {
  mode = next;
  posts = 0;
  checks = 0;
  opens = 0;
  closed = 0;
  release = null;
  sessions = ["向量检索与重排", "文档切片策略", "模型调用笔记"].map(session);
  history = new Map();
  requests = new Map();
  created = new Map();
  const sid = sessions[0].session_id;
  const row = complete(
    sid,
    uuid(),
    "为什么已经做了向量检索，还需要重排？",
    1,
    "向量检索负责先找出一批可能相关的片段，重排模型再逐一判断它们与问题的匹配程度。[S2]\n\n**如何搭配使用**\n\n- 先用向量索引召回候选片段。\n- 再用重排分数筛选最值得引用的资料。[S2]",
  );
  requests.set(row.request_id, row);
}
function complete(
  sid,
  rid,
  query,
  n,
  answer = "合成回答已提交 [S2]",
  ref = "S2",
) {
  const excerpt = "向量召回负责覆盖，重排用于调整候选片段的相关性顺序。";
  const sources = [
    {
      ref,
      document_id: uuid(),
      file_name: "知识库检索笔记.md",
      chunk_id: "a".repeat(64),
      section: "候选片段重排",
      start_line: "18",
      end_line: "22",
      start_char: "0",
      end_char: String(Array.from(excerpt).length),
      attempt_count: "1",
      content_sha256: "b".repeat(64),
      build_id: "c".repeat(32),
      excerpt,
    },
  ];
  const now = new Date().toISOString();
  const common = { request_id: rid, turn_no: n, created_at: now };
  const user = {
    ...common,
    role: "user",
    message_id: uuid(),
    seq: n * 2 - 1,
    content: query,
    sources: [],
  };
  const assistant = {
    ...common,
    role: "assistant",
    message_id: uuid(),
    seq: n * 2,
    content: answer,
    sources,
  };
  history.set(sid, [...(history.get(sid) ?? []), user, assistant]);
  return {
    session_id: sid,
    request_id: rid,
    turn_no: n,
    answer,
    sources,
    user_message_id: user.message_id,
    assistant_message_id: assistant.message_id,
    user_seq: user.seq,
    assistant_seq: assistant.seq,
    completed_at: now,
  };
}
reset("normal");
createServer(async (req, res) => {
  const path = new URL(req.url, "http://127.0.0.1").pathname;
  const json = (value, code = 200) => {
    res.writeHead(code, {
      "content-type": "application/json",
      "cache-control": "no-store",
    });
    res.end(JSON.stringify(value));
  };
  if (path.startsWith("/test/reset/")) {
    reset(path.split("/").at(-1));
    return json({});
  }
  if (path === "/test/stats") return json({ posts, checks, opens, closed });
  if (path === "/test/release") {
    release?.();
    return json({});
  }
  if (path === "/health/live") return json({ status: "alive" });
  if (path === "/health/ready")
    return mode === "readonly"
      ? json(
          {
            sessions_ready: true,
            chat_ready: false,
            code: "REMOTE_CONTEXT_DENIED",
          },
          503,
        )
      : json({ sessions_ready: true, chat_ready: true, code: null });
  if (!path.startsWith(root)) return json({}, 404);
  const [, sid, op, arg] = path.slice(root.length).split("/");
  if (req.method === "GET") {
    if (!sid) return json({ items: sessions, next_cursor: null });
    if (!op) return json(sessions.find((s) => s.session_id === sid));
    if (op === "messages")
      return json({ items: history.get(sid) ?? [], next_before_turn: null });
    if (op === "requests") {
      checks++;
      const r = requests.get(arg);
      if (r?.failed)
        return json({
          request_id: arg,
          status: "FAILED",
          result: null,
          error_code: "AGENT_INVALID_CITATION",
          turn_no: r.turn_no,
        });
      if (!r || r.session_id !== sid)
        return json(
          {
            error: {
              code: "REQUEST_NOT_FOUND",
              message: "missing",
              request_id: arg,
              cause_code: null,
              next_action: "fix_input",
            },
          },
          404,
        );
      return json({
        request_id: arg,
        turn_no: r.turn_no,
        status: "COMPLETED",
        result: r,
        error_code: null,
      });
    }
  }
  let raw = "";
  for await (const chunk of req) raw += chunk;
  const data = JSON.parse(raw);
  if (!sid) {
    const prev = created.get(data.creation_id);
    if (prev) return json(prev);
    const item = session(data.title ?? "新会话");
    created.set(data.creation_id, item);
    sessions.unshift(item);
    return json(item, 201);
  }
  if (op !== "messages" || arg !== "stream") return json({}, 405);
  posts++;
  if (
    data.allow_remote_context !== true ||
    Object.keys(data).sort().join() !== "allow_remote_context,query,request_id"
  )
    return json({}, 422);
  const rid = data.request_id,
    n = (history.get(sid)?.length ?? 0) / 2 + 1;
  if (mode === "busy" && posts === 1) {
    requests.set(rid, { busy: true });
    return json(
      {
        error: {
          request_id: rid,
          code: "CHAT_BUSY",
          message: "busy",
          cause_code: null,
          next_action: "retry_same",
        },
      },
      429,
    );
  }
  if (mode === "busy" && !requests.get(rid)?.busy) return json({}, 409);
  let seq = 0;
  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-store",
  });
  const frame = (event, body) =>
    res.write(
      "event: " +
        event +
        "\ndata: " +
        JSON.stringify({
          v: 1,
          seq: ++seq,
          session_id: sid,
          request_id: rid,
          ...body,
        }) +
        "\n\n",
    );
  res.on("close", () => {
    if (!res.writableEnded) closed++;
  });
  opens++;
  frame("start", { turn_no: n, replayed: false });
  frame("tool_start", { name: "knowledge_search" });
  res.write(": ping\n\n");
  const finish = () => {
    if (res.destroyed) return;
    frame("tool_end", { name: "knowledge_search", outcome: "hits" });
    if (mode === "badref") {
      requests.set(rid, { failed: true, turn_no: n });
      frame("error", {
        http_status: 502,
        error: {
          code: "AGENT_INVALID_CITATION",
          request_id: rid,
          message: "invalid",
          cause_code: null,
          next_action: "new_request",
        },
      });
      res.end();
      return;
    }
    const r =
      mode === "citations"
        ? complete(
            sid,
            rid,
            data.query,
            n,
            "合成结论 [S1]。示例 `[S2]`，见 [编号 [S2] 说明](/doc)。\n\n```txt\n[S2]\n```",
            "S1",
          )
        : complete(sid, rid, data.query, n);
    requests.set(rid, r);
    frame("delta", { text: r.answer.slice(0, 2) });
    if (mode === "cut") {
      setTimeout(() => res.destroy(), 120);
      return;
    }
    if (mode === "hold") return;
    frame("delta", { text: r.answer.slice(2) });
    frame("completed", { result: r });
    res.end();
  };
  if (mode === "slow") release = finish;
  else finish();
}).listen(18186, "127.0.0.1");
