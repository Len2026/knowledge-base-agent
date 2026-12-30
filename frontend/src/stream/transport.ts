import { web, limit } from "../api/scope";
import { send, problem } from "../api/http";
import { one } from "../api/sessions";
import { id, valid, strip } from "../api/contracts";
import { frames, ensure, ProtocolError } from "./decode";
import { protocol, type Progress, type Terminal } from "./protocol";
export type Approved = {
  sid: string;
  rid: string;
  query: string;
  approved: true;
  allowWeb?: true;
};
export async function deliver(
  input: Approved,
  stop: AbortController,
  onProgress: (p: Progress) => void,
): Promise<Terminal> {
  const { sid, rid, query } = input;
  ensure(
    input.approved === true &&
      id.safeParse(rid).success &&
      (web ? input.allowWeb === true : input.allowWeb === undefined) &&
      valid(query, limit) &&
      query === strip(query),
  );
  const consume = protocol(sid, rid, onProgress);
  let timer = setTimeout(() => stop.abort(), 210000);
  const timeout = () => {
    // A throttled tab can have readable data waiting in the browser.
    if (typeof document !== "undefined" && document.hidden) {
      timer = setTimeout(timeout, 60000);
      return;
    }
    stop.abort();
  };
  const alive = () => {
    clearTimeout(timer);
    timer = setTimeout(timeout, 60000);
  };
  try {
    const r = await send(
      one(sid) + "/messages/stream",
      {
        request_id: rid,
        query,
        allow_remote_context: true,
        ...(web ? { allow_web_search: true } : {}),
      },
      stop.signal,
      true,
    );
    if (r.status !== 200) throw await problem(r);
    ensure(
      /^text\/event-stream\s*;\s*charset="?utf-8"?$/i.test(
        r.headers.get("content-type") ?? "",
      ) && r.body,
    );
    alive();
    for await (const frame of frames(r.body, alive)) {
      const terminal = consume(frame.event, frame.body);
      alive();
      if (terminal) return terminal;
    }
    throw new ProtocolError();
  } finally {
    clearTimeout(timer);
    stop.abort();
  }
}
