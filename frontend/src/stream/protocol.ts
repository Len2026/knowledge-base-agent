import { z } from "zod";
import {
  result,
  id,
  detail,
  chars,
  type Result,
  type Detail,
} from "../api/contracts";
import { ensure } from "./decode";
const common = {
  v: z.literal(1),
  session_id: id,
  request_id: id,
  seq: z.int().positive(),
};
const name = z.literal("knowledge_search");
const rules = {
  start: z.strictObject({
    ...common,
    turn_no: z.int().positive(),
    replayed: z.boolean(),
  }),
  tool_start: z.strictObject({ ...common, name }),
  tool_end: z.strictObject({
    ...common,
    name,
    outcome: z.enum(["hits", "no_evidence"]),
  }),
  delta: z.strictObject({
    ...common,
    text: z
      .string()
      .min(1)
      .refine((t) => chars(t) <= 128),
  }),
  completed: z.strictObject({ ...common, result }),
  error: z.strictObject({
    ...common,
    http_status: z.int().min(400).max(599),
    error: detail,
  }),
};
export type Progress = {
  stage:
    "accepted" | "replay" | "search" | "hits" | "no_evidence" | "receiving";
  text: string;
  turn: number;
};
export type Terminal =
  { result: Result; replayed: boolean } | { status: number; detail: Detail };
export function protocol(
  sid: string,
  rid: string,
  progress: (p: Progress) => void,
) {
  let seq = 0,
    turn = 0,
    replayed = false,
    text = "",
    closed = false;
  let stage: Progress["stage"] = "accepted",
    empty = false,
    legacy = false;
  return (event: string, body: unknown): Terminal | undefined => {
    ensure(!closed && Object.hasOwn(rules, event));
    const header = z.object(common).parse(body);
    ensure(
      header.seq === ++seq &&
        header.session_id === sid &&
        header.request_id === rid,
    );
    ensure((seq === 1) === (event === "start"));
    if (event === "start") {
      const data = rules.start.parse(body);
      turn = data.turn_no;
      replayed = data.replayed;
      stage = replayed ? "replay" : "accepted";
    } else if (event === "completed") {
      const r = rules.completed.parse(body).result;
      ensure(
        r.session_id === sid && r.request_id === rid && r.turn_no === turn,
      );
      ensure(replayed ? seq === 2 : stage === "receiving" && r.answer === text);
      if (!replayed) {
        const insufficient =
          r.answer === "当前知识库没有足够依据回答这个问题。";
        if (empty) ensure(insufficient);
        ensure(
          legacy || insufficient ? !r.sources.length : r.sources.length > 0,
        );
      }
      const refs = Array.from(
        new Set(
          Array.from(
            r.answer.matchAll(/(?<![\[［【\\])\[(S[1-5])\](?![\]］】])/g),
            (m) => m[1],
          ),
        ),
      );
      ensure(refs.join() === r.sources.map((s) => s.ref).join());
      closed = true;
      return { result: r, replayed };
    } else {
      ensure(!replayed);
      if (event === "error") {
        ensure(stage !== "receiving");
        const data = rules.error.parse(body);
        ensure(!data.error.request_id || data.error.request_id === rid);
        closed = true;
        return { status: data.http_status, detail: data.error };
      }
      if (event === "tool_start") {
        ensure(stage === "accepted");
        rules.tool_start.parse(body);
        stage = "search";
      } else if (event === "tool_end") {
        ensure(stage === "search");
        stage = rules.tool_end.parse(body).outcome;
        empty = stage === "no_evidence";
      } else {
        ensure(event === "delta" && stage !== "search");
        if (stage === "accepted") legacy = true;
        text += rules.delta.parse(body).text;
        ensure(text.length <= 1048576);
        stage = "receiving";
      }
    }
    progress({ stage, text, turn });
  };
}
