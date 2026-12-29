import { expect, test } from "@playwright/test";

test("literal markers do not trigger request-status recovery or corrupt saved history", async ({
  page,
  request,
}) => {
  const fixture = "http://127.0.0.1:18186/test/";
  await request.get(fixture + "reset/citations");
  await page.goto("/");
  await expect(page.getByText("如何搭配使用")).toBeVisible();
  await page.getByLabel("输入问题").fill("演示代码中的编号");
  await page.getByLabel("发送问题").click();
  await page.getByRole("button", { name: "确认并发送一次" }).click();

  // Wait for the saved pair, not just the provisional in-flight component.
  const answer = page.locator("article").filter({ hasText: "合成结论" });
  for (const reload of [false, true]) {
    if (reload) await page.reload();
    await expect(answer.getByLabel("查看来源 S1")).toHaveCount(1);
    await expect(answer.getByLabel("查看来源 S2")).toHaveCount(0);
    await expect(answer.locator("pre code")).toContainText("[S2]");
    await expect(answer.getByText("来源暂无法核对")).toHaveCount(0);
    expect(await (await request.get(fixture + "stats")).json()).toMatchObject({
      posts: 1,
      checks: 0,
    });
  }
});
