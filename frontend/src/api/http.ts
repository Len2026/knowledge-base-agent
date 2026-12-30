import { scoped } from "./scope";
import { z } from "zod";
import * as c from "./contracts";
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail?: c.Detail,
  ) {
    super("服务响应异常");
  }
}
export async function problem(r: Response) {
  const body = c.failure.safeParse(await r.json().catch(() => null));
  return new ApiError(r.status, body.success ? body.data.error : undefined);
}
export function send(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  stream = false,
) {
  return fetch(scoped(path), {
    method: body ? "POST" : "GET",
    mode: "same-origin",
    cache: "no-store",
    credentials: "omit",
    redirect: "error",
    signal: signal ?? AbortSignal.timeout(20000),
    headers: {
      Accept: stream ? "text/event-stream" : "application/json",
      ...(body ? { "Content-Type": "application/json" } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
}
export async function read<T>(
  path: string,
  schema: z.ZodType<T>,
  body?: unknown,
) {
  const res = await send(path, body);
  const health = path === "/health/ready";
  if (!res.ok && !(health && res.status === 503)) throw await problem(res);
  const parsed = schema.safeParse(await res.json().catch(() => null));
  if (!parsed.success) throw new ApiError(res.status);
  if (health && (res.status === 200) !== (parsed.data as c.Ready).chat_ready)
    throw new ApiError(0);
  return parsed.data;
}
export async function health() {
  await read("/health/live", c.live);
  return read("/health/ready", c.ready);
}
