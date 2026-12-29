import { expect, it } from "vitest";
import { matchesCitations } from "../../src/markdown/citations";

const first = { ref: "S1" } as const;
const second = { ref: "S2" } as const;
it("uses first prose occurrence, preserves adjacency and rejects reordered snapshots", () => {
  const text = "`[S1]` **[S2]** 后文 [S1][S2]";
  expect(matchesCitations(text, [second, first])).toBe(true);
  expect(matchesCitations(text, [first, second])).toBe(false);
});
it("skips nested link text, reference links and tilde fences with CRLF", () => {
  const text = [
    "> ~~~text",
    "> [S2]",
    "> ~~~",
    "",
    "[相关 **[S2]** 资料][note]，正文 [S1]",
    "",
    "[note]: /example",
  ].join("\r\n");
  expect(matchesCitations(text, [first])).toBe(true);
});
it("keeps escaped, entity-encoded and nested bracket examples literal", () => {
  expect(
    matchesCitations("\\[S2] &#91;S2] [[S2]] 【[S2]】 [S1]", [first]),
  ).toBe(true);
});
it("does not silently discard a snapshot entry found only inside code", () => {
  expect(matchesCitations("[S1] `[S2]`", [first, second])).toBe(false);
});
