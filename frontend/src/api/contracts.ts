import { web, safeSource, insufficient } from "./scope";
import { matchesCitations } from "../markdown/citations";
import { z } from "zod";
export const id = z
  .string()
  .regex(
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
  );
const positive = z.int().positive();
const time = z.iso.datetime({ offset: true });
export const chars = (s: string) => Array.from(s).length;
export const strip = (s: string) =>
  s.replace(
    /^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu,
    "",
  );
export const valid = (s: string, n: number) =>
  strip(s) !== "" && !/[\0\uD800-\uDFFF]/u.test(s) && chars(strip(s)) <= n;
const text = z.string().refine((s) => valid(s, Number.MAX_SAFE_INTEGER));
const hash = z.string().regex(/^[0-9a-f]{64}$/);
const digits = z.string().regex(/^[1-9]\d{0,18}$/);
const ref = z.string().regex(/^S[1-5]$/);
const localSource = z
  .strictObject({
    ref,
    file_name: text,
    document_id: id,
    section: z.string(),
    chunk_id: hash,
    content_sha256: hash,
    build_id: z.string().regex(/^[a-f0-9]{32}$/),
    start_line: digits,
    end_line: digits,
    start_char: z.union([z.literal("0"), digits]),
    end_char: digits,
    attempt_count: digits,
    excerpt: z.string().min(1),
  })
  .refine(
    (s) =>
      [s.end_line, s.start_line, s.end_char, s.start_char].every((v) =>
        /^\d{1,19}$/.test(v),
      ) &&
      BigInt(s.end_line) >= BigInt(s.start_line) &&
      chars(s.excerpt) ===
        Math.min(240, Number(BigInt(s.end_char) - BigInt(s.start_char))),
  );
const webSource = z.strictObject({
  kind: z.literal("web"),
  ref,
  title: text.refine((v) => chars(v) <= 160),
  url: z.string().max(2048).refine(safeSource),
  excerpt: text.refine((v) => chars(v) <= 240),
  retrieved_at: z.iso.datetime({ precision: 3 }),
});
export const source = web ? webSource : localSource;
const sources = z
  .array(source)
  .max(5)
  .refine(
    (a) =>
      new Set(a.map((x) => x.ref)).size === a.length &&
      new Set(a.map((x) => ("url" in x ? x.url : x.chunk_id))).size ===
        a.length &&
      new Set(a.map((x) => ("url" in x ? x.retrieved_at : x.build_id))).size <=
        1,
  );
function validWeb(body: string, items: Source[]) {
  return (
    !web ||
    ((body === insufficient) === (items.length === 0) &&
      matchesCitations(body, items))
  );
}
export const session = z.strictObject({
  session_id: id,
  title: text.refine((t) => valid(t, 80)),
  created_at: time,
});
export const sessions = z.strictObject({
  items: z.array(session),
  next_cursor: z.string().min(1).max(192).nullable(),
});
export const message = z
  .strictObject({
    message_id: id,
    request_id: id,
    turn_no: positive,
    seq: positive,
    role: z.enum(["user", "assistant"]),
    content: text,
    created_at: time,
    sources,
  })
  .refine(
    (m) =>
      m.seq === 2 * m.turn_no - (m.role === "user" ? 1 : 0) &&
      (m.role === "assistant"
        ? validWeb(m.content, m.sources)
        : !m.sources.length && valid(m.content, web ? 256 : 2000)),
  );
export const history = z
  .strictObject({
    items: z.array(message),
    next_before_turn: positive.nullable(),
  })
  .refine(
    ({ items: a, next_before_turn: n }) =>
      a.length % 2 === 0 &&
      a.every(
        (m, i) =>
          m.role === (i % 2 ? "assistant" : "user") &&
          (!i || a[i - 1].seq < m.seq) &&
          (!(i % 2) ||
            (a[i - 1].request_id === m.request_id &&
              a[i - 1].turn_no === m.turn_no)),
      ) &&
      new Set(a.map((m) => m.message_id)).size === a.length &&
      new Set(a.map((m) => m.request_id)).size === a.length / 2 &&
      (!n || a[0]?.turn_no === n),
  );
export const result = z
  .strictObject({
    session_id: id,
    request_id: id,
    answer: text,
    sources,
    turn_no: positive,
    user_message_id: id,
    assistant_message_id: id,
    user_seq: positive,
    assistant_seq: positive,
    completed_at: time,
  })
  .refine(
    (r) =>
      validWeb(r.answer, r.sources) &&
      r.user_message_id !== r.assistant_message_id &&
      r.user_seq === 2 * r.turn_no - 1 &&
      r.assistant_seq === 2 * r.turn_no,
  );
const code = z.string().regex(/^[A-Z][A-Z0-9_]{1,64}$/);
export const status = z
  .strictObject({
    request_id: id,
    status: z.enum(["PROCESSING", "COMPLETED", "FAILED"]),
    turn_no: positive,
    result: result.nullable(),
    error_code: code.nullable(),
  })
  .refine(
    (s) =>
      (s.status === "COMPLETED") === !!s.result &&
      (s.status === "FAILED") === !!s.error_code &&
      (!s.result ||
        (s.result.request_id === s.request_id &&
          s.turn_no === s.result.turn_no)),
  );
export const detail = z.strictObject({
  code,
  message: z.string(),
  request_id: id.nullable(),
  cause_code: code.nullable(),
  next_action: z.enum([
    "fix_input",
    "check_request",
    "retry_same",
    "new_request",
    "check_service",
    "none",
  ]),
});
export const failure = z.strictObject({ error: detail });
export const live = z.strictObject({ status: z.literal("alive") });
export const ready = z
  .strictObject({
    sessions_ready: z.boolean(),
    chat_ready: z.boolean(),
    code: code.nullable(),
  })
  .refine((r) => !r.chat_ready || r.sessions_ready);
export type Session = z.infer<typeof session>;
export type Message = z.infer<typeof message>;
export type Source = z.infer<typeof source>;
export type Result = z.infer<typeof result>;
export type Detail = z.infer<typeof detail>;
export type Ready = z.infer<typeof ready>;
