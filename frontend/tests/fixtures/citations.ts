import type { Source } from "../../src/api/contracts";

export const citation: Source = {
  ref: "S1",
  document_id: "01234567-89ab-4def-8123-456789abcdef",
  file_name: "合成资料.md",
  section: "示例",
  start_line: "1",
  end_line: "1",
  start_char: "0",
  end_char: "2",
  attempt_count: "1",
  chunk_id: "a".repeat(64),
  content_sha256: "b".repeat(64),
  build_id: "c".repeat(32),
  excerpt: "证据",
};

export const illustrations = [
  {
    name: "fenced code",
    body: "```ts\nconst label = '[S2]';\n```\n\n正文 [S1]",
  },
  { name: "inline code", body: "正文 [S1]，示例 ``a ` [S2]``" },
  {
    name: "link label",
    body: "正文 [S1]，查看 [示例 [S2] 说明](https://example.org/page)",
  },
];
