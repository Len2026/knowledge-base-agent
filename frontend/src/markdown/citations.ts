import type { Nodes } from "mdast";
import gfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";
import type { Source } from "../api/contracts";

// Use the same Markdown grammar as Answer, without rendering or fetching anything.
const parser = unified().use(remarkParse).use(gfm).freeze();

// Preserve the backend's literal marker boundaries, including escaped brackets.
// Call this only on original text ranges, before Markdown decodes entities.
export function citationMarkers(raw: string) {
  return raw.matchAll(/(?<![\[［【\\])\[(S[1-5])\](?![\]］】])/g);
}

export function matchesCitations(
  body: string,
  sources: readonly Pick<Source, "ref">[],
): boolean {
  if (!body.includes("[S")) return sources.length === 0;
  const refs = new Set<string>();
  function visit(node: Nodes): void {
    switch (node.type) {
      case "code":
      case "inlineCode":
      case "link":
      case "linkReference":
        return;
      case "text": {
        const start = node.position?.start.offset;
        const end = node.position?.end.offset;
        if (start === undefined || end === undefined) return;
        for (const match of citationMarkers(body.slice(start, end))) {
          refs.add(match[1]);
        }
        return;
      }
      default:
        if ("children" in node) node.children.forEach(visit);
    }
  }
  try {
    visit(parser.parse(body));
  } catch {
    // Fail closed: protocol will recheck status and Answer will render plain text.
    return false;
  }
  return (
    refs.size === sources.length &&
    Array.from(refs).every((ref, i) => ref === sources[i].ref)
  );
}
