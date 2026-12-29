// @vitest-environment jsdom
import { it, expect, vi } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { Answer } from "../../src/markdown/Answer";
import type { Source } from "../../src/api/contracts";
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
