// @vitest-environment jsdom
import { it, vi, expect, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Health } from "../../src/components/Health";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
it("reads degraded readiness without POST", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ status: "alive" }))
    .mockResolvedValueOnce(
      Response.json(
        {
          sessions_ready: true,
          chat_ready: false,
          code: "REMOTE_CONTEXT_DENIED",
        },
        { status: 503 },
      ),
    );
  vi.stubGlobal("fetch", fetch);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Health />
    </QueryClientProvider>,
  );
  expect(await screen.findByText("仅会话可用")).toBeTruthy();
  expect(fetch.mock.calls.map((c) => c[1].method)).toEqual(["GET", "GET"]);
});
