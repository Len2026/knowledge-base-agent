// @vitest-environment jsdom
import { citation, illustrations } from "../fixtures/citations";
import { it, expect, vi, afterEach } from "vitest";
import { render, fireEvent, cleanup } from "@testing-library/react";
import { Answer } from "../../src/markdown/Answer";
import type { Source } from "../../src/api/contracts";
afterEach(cleanup);
it("links matching plain references, never code or images or HTML", () => {
  const open = vi.fn(),
    s = { ref: "S2" } as Source;
  const root = render(
    <Answer
      body={
        "正文 [S2][S2] \n\n`[S2]` ![pic](https://example.com/a) <img src=x> [link](https://example.com)"
      }
      sources={[s]}
      open={open}
    />,
  );
  const buttons = root.getAllByLabelText("查看来源 S2");
  expect(buttons).toHaveLength(2);
  fireEvent.click(buttons[1]);
  expect(open).toHaveBeenCalledWith(s);
  expect(root.container.querySelector("img,a,script")).toBeNull();
});

it.each(illustrations)(
  "keeps prose buttons and literal text in $name",
  ({ body, name }) => {
    const open = vi.fn();
    const root = render(
      <Answer body={body} sources={[citation]} open={open} />,
    );
    expect(root.queryByText("来源暂无法核对")).toBeNull();
    const button = root.getByRole("button", { name: "查看来源 S1" });
    fireEvent.click(button);
    expect(open).toHaveBeenCalledWith(citation);
    expect(root.queryByLabelText("查看来源 S2")).toBeNull();
    expect(root.container.textContent).toContain("[S2]");
    if (name === "fenced code")
      expect(root.container.querySelector("pre code")?.textContent).toContain(
        "[S2]",
      );
    if (name === "inline code")
      expect(root.container.querySelector("code")?.textContent).toContain(
        "[S2]",
      );
    expect(
      root.container.querySelector("a, pre button, code button"),
    ).toBeNull();
  },
);
it("keeps the mismatch fallback for unknown prose markers", () => {
  const root = render(
    <Answer body="正文 [S1] 和 [S2]" sources={[citation]} open={vi.fn()} />,
  );
  expect(root.getByText("来源暂无法核对")).toBeTruthy();
  expect(root.queryByLabelText("查看来源 S1")).toBeNull();
});
it("keeps real buttons next to escapes and entities", () => {
  const root = render(
    <Answer
      body={"\\[S2] &amp; 正文 [S1]"}
      sources={[citation]}
      open={vi.fn()}
    />,
  );
  expect(root.getByLabelText("查看来源 S1")).toBeTruthy();
  expect(root.queryByLabelText("查看来源 S2")).toBeNull();
  expect(root.container.textContent).toContain("[S2] & 正文");
});
