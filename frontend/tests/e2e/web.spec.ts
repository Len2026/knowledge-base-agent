import { test, expect } from "@playwright/test";
import { randomUUID } from "node:crypto";

for (const disconnect of [false, true]) {
  test(
    "web consent, sources and original request recovery " + disconnect,
    async ({ page }) => {
      const sid = randomUUID(),
        now = new Date().toISOString();
      let posts = 0,
        checks = 0,
        rid = "";
      const question = "Python 任务组如何等待？",
        answer = "退出上下文时等待任务。[S1]";
      const result = {
        session_id: sid,
        request_id: "",
        turn_no: 1,
        user_seq: 1,
        assistant_seq: 2,
        user_message_id: randomUUID(),
        assistant_message_id: randomUUID(),
        completed_at: now,
        answer,
        sources: [
          {
            kind: "web",
            ref: "S1",
            title: "合成说明",
            url: "https://docs.example.org/tasks",
            excerpt: "任务说明",
            retrieved_at: now,
          },
        ],
      };
      const outside: string[] = [];
      page.on("request", (request) => {
        if (!request.url().startsWith("http://127.0.0.1:5186/"))
          outside.push(request.url());
      });
      await page.route("**/health/ready*", (route) => {
        expect(new URL(route.request().url()).search).toBe("?scope=web");
        return route.fulfill({
          json: { sessions_ready: true, chat_ready: true, code: null },
        });
      });
      await page.route("**/api/v1/sessions**", async (route) => {
        const req = route.request(),
          url = new URL(req.url());
        expect(url.searchParams.getAll("scope")).toEqual(["web"]);
        if (url.pathname.endsWith("/sessions"))
          return route.fulfill({
            json: {
              items: [{ session_id: sid, title: "网页笔记", created_at: now }],
              next_cursor: null,
            },
          });
        if (url.pathname.endsWith("/messages"))
          return route.fulfill({ json: { items: [], next_before_turn: null } });
        if (url.pathname.includes("/requests/")) {
          expect(url.pathname.endsWith("/requests/" + rid)).toBe(true);
          checks++;
          return route.fulfill({
            json: {
              request_id: rid,
              status: "COMPLETED",
              turn_no: 1,
              result,
              error_code: null,
            },
          });
        }
        expect(url.pathname.endsWith("/messages/stream")).toBe(true);
        posts++;
        rid = req.postDataJSON().request_id;
        expect(req.postDataJSON()).toEqual({
          query: question,
          request_id: rid,
          allow_remote_context: true,
          allow_web_search: true,
        });
        result.request_id = rid;
        const payloads: [string, object][] = [
          ["start", { turn_no: 1, replayed: false }],
          ["tool_start", { name: "web_search" }],
          ["tool_end", { name: "web_search", outcome: "hits" }],
          ["delta", { text: answer }],
          ["completed", { result }],
        ];
        const body = payloads
          .slice(0, disconnect ? 2 : 5)
          .map(
            ([event, data], i) =>
              "event: " +
              event +
              "\ndata: " +
              JSON.stringify({
                v: 2,
                session_id: sid,
                request_id: rid,
                seq: i + 1,
                ...data,
              }) +
              "\n\n",
          )
          .join("");
        return route.fulfill({
          body,
          contentType: "text/event-stream; charset=utf-8",
        });
      });
      await page.goto("/?scope=web");
      const input = page.getByLabel("输入问题");
      await input.fill("x".repeat(257));
      await expect(page.getByLabel("发送问题")).toBeDisabled();
      await input.fill(" " + question + " ");
      await page.getByLabel("发送问题").click();
      const dialog = page.getByRole("dialog");
      await expect(dialog).toContainText("Tavily");
      await expect(dialog).toContainText(question);
      await dialog.getByText("取消").click();
      expect(posts).toBe(0);
      await page.getByLabel("发送问题").click();
      await page.getByText("同意并搜索一次").click();
      await page.getByLabel("查看来源 S1").click();
      const link = page.getByRole("link", { name: /docs.example.org/ });
      await expect(link).toHaveAttribute("rel", "noopener noreferrer");
      await expect(link).toHaveAttribute("href", result.sources[0].url);
      expect(posts).toBe(1);
      expect(checks).toBe(disconnect ? 1 : 0);
      expect(outside).toEqual([]);
    },
  );
}
