import {
  test,
  expect,
  type Page,
  type APIRequestContext,
} from "@playwright/test";
const fixture = "http://127.0.0.1:18186/test/";
const stats = async (api: APIRequestContext) =>
  (await api.get(fixture + "stats")).json();
async function setup(page: Page, api: APIRequestContext, mode: string) {
  await api.get(fixture + "reset/" + mode);
  await page.goto("/");
  await expect(page.getByText("如何搭配使用")).toBeVisible();
}
async function ask(page: Page) {
  await page.getByLabel("输入问题").fill("本轮仅使用合成数据");
  await page.getByLabel("发送问题").click();
  await page.getByRole("button", { name: "确认并发送一次" }).click();
}
test("degraded read, local creation, no inference", async ({
  page,
  request,
}) => {
  await setup(page, request, "readonly");
  await expect(page.getByLabel("输入问题")).toBeDisabled();
  await page.getByRole("button", { name: "新建会话" }).click();
  await page.getByLabel("会话标题").fill("离线笔记");
  await page.getByRole("button", { name: "创建", exact: true }).click();
  await expect(page.getByRole("heading", { name: "离线笔记" })).toBeVisible();
  expect((await stats(request)).posts).toBe(0);
});
for (const viewport of [
  { width: 1280, height: 720 },
  { width: 390, height: 800 },
]) {
  test(`consent overlay stays translucent at ${viewport.width}px`, async ({
    page,
    request,
  }) => {
    await page.setViewportSize(viewport);
    await setup(page, request, "normal");
    await page.getByLabel("输入问题").fill("仅检查授权遮罩");
    await page.getByLabel("发送问题").click();
    const dialog = page.getByRole("dialog", { name: "确认本次外发" });
    const overlay = page.locator('[data-slot="dialog-overlay"]');
    await expect(dialog).toBeVisible();
    await expect(overlay).toBeVisible();
    expect(await overlay.boundingBox()).toEqual({ x: 0, y: 0, ...viewport });

    // Exercise the computed style with and without a conflicting page rule.
    const checkOverlay = async () => {
      await expect(overlay).toHaveCSS("background-color", "rgb(0, 0, 0)");
      await expect(overlay).toHaveCSS("background-image", "none");
      await expect(overlay).toHaveCSS("opacity", "0.4");
      await expect(dialog).toHaveCSS("opacity", "1");
    };
    await checkOverlay();
    await page.addStyleTag({
      content: 'body [data-slot="dialog-overlay"] { background: green; }',
    });
    await checkOverlay();
    await dialog.getByRole("button", { name: "取消" }).click();
    await expect(overlay).toHaveCount(0);
    expect((await stats(request)).posts).toBe(0);
  });
}

test("cancel, consent, early progress, final sources and zero external URLs", async ({
  page,
  request,
}) => {
  const foreign: string[] = [];
  page.on("request", (r) => {
    if (new URL(r.url()).hostname !== "127.0.0.1") foreign.push("unexpected");
  });
  await setup(page, request, "slow");
  await page.getByLabel("输入问题").fill("取消");
  await page.getByLabel("输入问题").press("Enter");
  await expect(page.getByRole("button", { name: "取消" })).toBeFocused();
  await page.keyboard.press("Escape");
  expect((await stats(request)).posts).toBe(0);
  await ask(page);
  await expect(
    page.getByRole("status").filter({ hasText: "正在检索知识库" }),
  ).toBeVisible();
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    0,
  );
  await request.get(fixture + "release");
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    1,
  );
  await page.getByLabel("查看来源 S2").last().click();
  await expect(
    page.getByText("知识库检索笔记.md", { exact: false }),
  ).toBeVisible();
  expect(foreign).toEqual([]);
  expect((await stats(request)).posts).toBe(1);
});
for (const mode of ["cut", "hold", "reload"]) {
  test("reconciles " + mode + " with GET only", async ({ page, request }) => {
    await setup(page, request, mode === "reload" ? "hold" : mode);
    await ask(page);
    if (mode !== "cut") {
      await expect(
        page.getByText("正在接收已保存的回答", { exact: false }).first(),
      ).toBeVisible();
      expect(
        await page.evaluate(() => JSON.stringify(sessionStorage)),
      ).not.toContain("本轮仅使用");
      if (mode === "reload") await page.reload();
      else await page.getByRole("button", { name: "停止接收" }).click();
      await expect.poll(async () => (await stats(request)).closed).toBe(1);
    }
    await expect
      .poll(async () => (await stats(request)).checks)
      .toBeGreaterThan(0);
    await expect(
      page.getByText("合成回答已提交", { exact: false }),
    ).toHaveCount(1);
    await expect(page.getByText("本轮仅使用合成数据")).toHaveCount(1);
    await expect
      .poll(async () => page.evaluate(() => sessionStorage.length))
      .toBe(0);
    expect((await stats(request)).posts).toBe(1);
  });
}
test("mobile drawer, citation and keyboard dismissal", async ({
  page,
  request,
}) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await setup(page, request, "normal");
  await page.getByLabel("查看来源 S2").first().click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByLabel("打开会话列表").click();
  await page.getByText("文档切片策略").click();
  await expect(
    page.getByRole("heading", { name: "文档切片策略" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
});
test("proxy rejects a foreign origin", async ({ request }) => {
  const response = await request.get("/health/live", {
    headers: { Origin: "https://example.org" },
  });
  expect(response.status()).toBe(403);
});

test("invalid citation emits zero answer and leaves only a recoverable draft", async ({
  page,
  request,
}) => {
  await setup(page, request, "badref");
  await ask(page);
  await expect(page.getByText("引用校验未通过，未保存回答")).toBeVisible();
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    0,
  );
  await page.getByRole("button", { name: "恢复为草稿" }).click();
  await expect(page.getByLabel("输入问题")).toHaveValue("本轮仅使用合成数据");
  expect(await stats(request)).toMatchObject({ posts: 1, checks: 1 });
});
test("busy admission waits for a new confirmation and reuses the original key", async ({
  page,
  request,
}) => {
  await setup(page, request, "busy");
  await ask(page);
  await page.getByRole("button", { name: "按原请求重试" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  expect((await stats(request)).posts).toBe(1);
  await page.getByRole("button", { name: "确认并发送一次" }).click();
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    1,
  );
  expect((await stats(request)).posts).toBe(2);
});
test("switching sessions never moves the running stream to a different conversation", async ({
  page,
  request,
}) => {
  await setup(page, request, "slow");
  await ask(page);
  await expect(
    page.getByRole("status").filter({ hasText: "正在检索知识库" }),
  ).toBeVisible();
  await page.getByText("文档切片策略").click();
  await page.getByLabel("输入问题").fill("另一会话的草稿");
  await request.get(fixture + "release");
  await expect(page.getByText("正在检索知识库")).toHaveCount(0);
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    0,
  );
  await page.getByText("向量检索与重排").click();
  await expect(page.getByText("合成回答已提交", { exact: false })).toHaveCount(
    1,
  );
  await page.getByText("文档切片策略").click();
  await expect(page.getByLabel("输入问题")).toHaveValue("另一会话的草稿");
  expect((await stats(request)).posts).toBe(1);
});
