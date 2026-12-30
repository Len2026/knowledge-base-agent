import { web, area, limit } from "../api/scope";
import { create } from "zustand";
import { z } from "zod";
import {
  id,
  status,
  strip,
  valid,
  type Result,
  type Session,
  type Ready,
} from "../api/contracts";
import { read, ApiError } from "../api/http";
import { one, getSession } from "../api/sessions";
import { deliver } from "../stream/transport";
import type { Progress } from "../stream/protocol";

type Phase =
  | Progress["stage"]
  | "sending"
  | "checking"
  | "paused"
  | "missing"
  | "failed"
  | "retry"
  | "saved"
  | "blocked";
export type Turn = {
  sid: string;
  rid: string;
  phase: Phase;
  query?: string;
  turn?: number;
  text?: string;
  reason?: string;
  result?: Result;
  replay?: boolean;
};
const key = web
  ? "knowledge-agent:8000:pending:web:v2"
  : "knowledge-agent:8000:pending:v1";
export function restore(): Record<string, Turn> {
  try {
    const pairs = z
      .array(z.tuple([id, id]))
      .max(100)
      .parse(JSON.parse(sessionStorage.getItem(key) ?? "[]"));
    return Object.fromEntries(
      pairs.map(([sid, rid]) => [
        sid,
        { sid, rid, phase: "paused", reason: "正在核对上次请求" },
      ]),
    );
  } catch {
    return {};
  }
}
function canStore() {
  try {
    sessionStorage.setItem(key + ":probe", "");
    sessionStorage.removeItem(key + ":probe");
    return true;
  } catch {
    return false;
  }
}
export const useChat = create<{
  turns: Record<string, Turn>;
  drafts: Record<string, string>;
  restored: Session[];
  storage: boolean;
}>(() => ({ turns: restore(), drafts: {}, restored: [], storage: canStore() }));
const now = useChat.getState;
export const active = (t?: Turn) =>
  !!t && !["saved", "failed", "retry", "blocked"].includes(t.phase);
export const sending = (t?: Turn) =>
  active(t) && !["paused", "missing", "checking"].includes(t!.phase);
export const capacity = (turns: Record<string, Turn>) =>
  Object.values(turns).filter((t) => sending(t) || t.phase === "checking")
    .length >= 2;
export function draft(sid: string, value: string) {
  useChat.setState((s) => ({ drafts: { ...s.drafts, [sid]: value } }));
}
function persist() {
  try {
    const pairs = Object.values(now().turns)
      .filter(active)
      .map((t) => [t.sid, t.rid]);
    if (pairs.length) sessionStorage.setItem(key, JSON.stringify(pairs));
    else sessionStorage.removeItem(key);
  } catch {
    useChat.setState({ storage: false });
  }
}
const running = new Map<string, AbortController>();
const jobs = new Map<string, ReturnType<typeof setTimeout>>();
const polling = new Set<string>();
let sessions = false,
  chat = false;
let refresh: (sid?: string) => void = () => {};
function set(t: Turn) {
  useChat.setState((s) => ({ turns: { ...s.turns, [t.sid]: t } }));
}
function change(t: Turn, patch: Partial<Turn>) {
  const prev = now().turns[t.sid];
  if (prev?.rid === t.rid) set({ ...prev, ...patch });
}
function end(t: Turn, patch: Partial<Turn>) {
  if (now().turns[t.sid]?.rid !== t.rid) return;
  clearTimeout(jobs.get(t.sid));
  jobs.delete(t.sid);
  change(t, { text: undefined, ...patch });
  persist();
  if (patch.phase === "saved") refresh(t.sid);
}
export function stop(sid: string) {
  running.get(sid)?.abort();
}
export function forget(sid: string) {
  const t = now().turns[sid];
  if (t?.phase === "missing" && !polling.has(sid)) {
    const turns = { ...now().turns };
    delete turns[sid];
    useChat.setState({ turns });
    persist();
  }
}
export function availability(
  ready: Ready | undefined,
  notify: (sid?: string) => void,
) {
  refresh = notify;
  chat = !!ready?.chat_ready;
  const resumed = !sessions && !!ready?.sessions_ready;
  sessions = !!ready?.sessions_ready;
  if (!resumed) return;
  for (const t of Object.values(now().turns)) {
    if (!active(t) || running.has(t.sid)) continue;
    void getSession(t.sid)
      .then((s) =>
        useChat.setState((prev) => ({
          restored: [
            s,
            ...prev.restored.filter((a) => a.session_id !== s.session_id),
          ],
        })),
      )
      .catch(() => {});
    void check(t.sid);
  }
}
export async function check(
  sid: string,
  attempt = 0,
  misses = 0,
  started = Date.now(),
) {
  const t = now().turns[sid];
  if (!active(t) || running.has(sid) || polling.has(sid)) return;
  clearTimeout(jobs.get(sid));
  jobs.delete(sid);
  const pause = (reason: string) =>
    change(t, { phase: "paused", reason, text: undefined });
  if (!sessions || Date.now() - started >= 180000) {
    pause("暂时无法确认，请稍后再次查询");
    return;
  }
  polling.add(sid);
  change(t, { phase: "checking", text: undefined, reason: "正在核对原请求" });
  function again(message: string, nextMisses = 0) {
    change(t, { reason: message });
    const delay = [1000, 2000, 4000, 8000][attempt] ?? 10000;
    jobs.set(
      sid,
      setTimeout(
        () => void check(sid, attempt + 1, nextMisses, started),
        delay,
      ),
    );
  }
  try {
    const state = await read(one(sid) + "/requests/" + t.rid, status);
    if (
      state.request_id !== t.rid ||
      (state.result && state.result.session_id !== sid) ||
      (t.turn && state.turn_no !== t.turn)
    ) {
      pause("返回的请求信息不一致，请核对服务环境");
      return;
    }
    if (state.result) end(t, { phase: "saved", result: state.result });
    else if (state.status === "FAILED")
      end(t, { phase: "failed", reason: explain(state.error_code!) });
    else {
      change(t, { turn: state.turn_no });
      again("原请求仍在处理，请稍候");
    }
  } catch (e) {
    const code = e instanceof ApiError ? e.detail?.code : undefined;
    if (code === "REQUEST_NOT_FOUND") {
      try {
        await getSession(sid);
      } catch {
        pause("原会话未能确认，请重新检查服务");
        refresh();
        return;
      }
      if (misses < 3) {
        again("暂未找到请求，正在复查", misses + 1);
        return;
      }
      if (t.turn) {
        pause("曾受理但未查到记录，请核对服务环境");
        return;
      }
      if (t.query)
        end(t, {
          phase: "retry",
          reason: "多次查询未找到请求，可按原题重新授权",
        });
      else
        change(t, {
          phase: "missing",
          reason: "未找到原请求，刷新后原题已清除。请先核对历史。",
        });
    } else if (code === "SESSION_NOT_FOUND") {
      pause("原会话不存在，请核对会话列表");
      refresh();
    } else again("连接暂不可用，将继续核对原请求");
  } finally {
    polling.delete(sid);
  }
}

const messages: Record<string, string> = {
  SESSION_NOT_FOUND: "未找到当前会话，请刷新列表",
  CHECKPOINT_UNAVAILABLE: "检查点存储不可用，请检查服务",
  INDEX_ACTIVE_CHANGED: "索引已更换，请重新启动问答服务",
  CHAT_NOT_READY: "问答服务未就绪，请重新检查服务",
  VALIDATION_ERROR: "请检查问题内容和输入长度",
  LLM_TIMEOUT: "模型响应超时，请核对服务后重新提问",
  LLM_CONNECTION_ERROR: "模型连接失败，请检查服务",
  LLM_AUTH_ERROR: "模型认证失败，请检查服务配置",
  SESSION_BUSY: "当前会话有其他提问在处理",
  CHAT_BUSY: "服务并发已满",
  INTERRUPTED: "原请求已中断，未保存完整问答",
  AGENT_SEARCH_REQUIRED: "本轮没有完成必要的知识库检索",
  AGENT_INVALID_CITATION: "引用校验未通过，未保存回答",
  WEB_SEARCH_NOT_READY: "网页搜索未启用，请检查服务设置",
  WEB_SEARCH_DENIED: "本次网页搜索尚未获准",
  WEB_SEARCH_TIMEOUT: "网页搜索超时，请先核对原请求",
  WEB_SEARCH_RATE_LIMIT: "搜索服务限流，请稍后再试",
  WEB_SEARCH_INVALID_RESPONSE: "搜索结果格式异常",
  WEB_SEARCH_UNAVAILABLE: "网页搜索服务暂不可用",
  REMOTE_CONTEXT_DENIED: "外发许可未通过，请检查服务和本次授权",
  IDEMPOTENCY_CONFLICT: "原请求与本题内容不同，请核对历史",
  LLM_RATE_LIMIT: "模型服务限流，请稍后再提问",
  CHAT_TIMEOUT: "本轮处理超时",
  ANSWER_TOO_LARGE: "回答超过存储限制，请缩小问题范围",
};
function explain(code: string) {
  return Object.hasOwn(messages, code)
    ? messages[code]
    : "本次未获得可用回答，请检查服务后再试";
}
export function propose(sid: string, original = false) {
  const t = now().turns[sid];
  if (!chat || active(t) || capacity(now().turns) || running.has(sid)) return;
  const query = original ? t?.query : strip(now().drafts[sid] ?? "");
  if (!query || !valid(query, limit) || (original && t?.phase !== "retry"))
    return;
  return {
    sid,
    query,
    area,
    reuse:
      original || (t?.phase === "retry" && query === t.query)
        ? t.rid
        : undefined,
  };
}
export type Proposal = NonNullable<ReturnType<typeof propose>>;
const consumed = new WeakSet<Proposal>();
export async function confirmOnce(intent: Proposal) {
  const { sid, query, reuse } = intent;
  const fresh = propose(sid, !!reuse);
  if (
    !fresh ||
    fresh.area !== intent.area ||
    fresh.query !== query ||
    fresh.reuse !== reuse ||
    consumed.has(intent)
  )
    return;
  consumed.add(intent);
  const rid = reuse ?? crypto.randomUUID(),
    controller = new AbortController();
  running.set(sid, controller);
  const t: Turn = { sid, rid, query, phase: "sending" };
  set(t);
  persist();
  if (strip(now().drafts[sid] ?? "") === query) draft(sid, "");
  try {
    const terminal = await deliver(
      {
        sid,
        rid,
        query,
        approved: true,
        ...(web ? { allowWeb: true as const } : {}),
      },
      controller,
      (p) => change(t, { phase: p.stage, turn: p.turn, text: p.text }),
    );
    if ("result" in terminal) {
      end(t, {
        phase: "saved",
        result: terminal.result,
        replay: terminal.replayed,
      });
      return;
    }
  } catch (e) {
    if (
      e instanceof ApiError &&
      e.detail &&
      (!e.detail.request_id || e.detail.request_id === rid)
    ) {
      const { code, next_action } = e.detail;
      if (
        next_action === "retry_same" &&
        ["CHAT_BUSY", "SESSION_BUSY"].includes(code)
      ) {
        end(t, { phase: "retry", reason: explain(code) });
        return;
      }
      if (next_action === "fix_input" || next_action === "check_service") {
        end(t, { phase: "blocked", reason: explain(code) });
        refresh();
        if (code !== "IDEMPOTENCY_CONFLICT") draft(sid, query);
        return;
      }
    }
  } finally {
    running.delete(sid);
  }
  // Once the request could have been accepted, only GET may resolve its outcome.
  await check(sid);
}
