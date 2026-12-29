import { request } from "node:http";
import type { Connect, Plugin } from "vite";

// No URL interpolation into upstream authority, no path-bearing proxy logs.
export function localApi(port: number, target: number): Plugin {
  const host = "127.0.0.1:" + port;
  const bridge: Connect.NextHandleFunction = (req, res, next) => {
    const deny = (status: number) => {
      res.statusCode = status;
      res.end();
    };
    if (
      req.headers.host !== host ||
      (req.headers.origin && req.headers.origin !== "http://" + host) ||
      req.headers["sec-fetch-site"] === "cross-site"
    )
      return deny(403);
    const path = req.url ?? "";
    if (!/^\/(?:health|api)(?:\/|\?|$)/i.test(path)) return next();
    if (
      !/^\/(?:health\/(?:live|ready)|api\/v1\/sessions(?:\/[a-f0-9-]{36}(?:\/(?:messages(?:\/stream)?|requests\/[a-f0-9-]{36}))?)?)(?:\?[^#]*)?$/.test(
        path,
      )
    )
      return deny(404);
    if (req.method !== "GET" && req.method !== "POST") return deny(405);
    if (req.method === "POST" && req.headers.origin !== "http://" + host)
      return deny(403);
    const headers: Record<string, string> = {};
    for (const key of ["content-type", "accept", "content-length"]) {
      const value = req.headers[key];
      if (typeof value === "string") headers[key] = value;
    }
    const upstream = request(
      {
        hostname: "127.0.0.1",
        port: target,
        path,
        method: req.method,
        headers,
        agent: false,
      },
      (incoming) => {
        res.statusCode = incoming.statusCode ?? 502;
        for (const key of [
          "content-type",
          "cache-control",
          "idempotent-replayed",
        ]) {
          const value = incoming.headers[key];
          if (value) res.setHeader(key, value);
        }
        incoming.on("error", () => res.destroy());
        res.flushHeaders();
        incoming.pipe(res);
      },
    );
    upstream.on("error", () => {
      if (!res.destroyed) {
        if (res.headersSent) res.destroy();
        else deny(502);
      }
    });
    req.on("error", () => upstream.destroy());
    res.on("close", () => upstream.destroy());
    req.pipe(upstream);
  };
  return {
    name: "loopback-api",
    configureServer(server) {
      server.middlewares.use(bridge);
    },
    configurePreviewServer(server) {
      server.middlewares.use(bridge);
    },
  };
}
