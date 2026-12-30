import { insufficient } from "../api/scope";
import { citationMarkers, matchesCitations } from "./citations";
import { decodeString } from "micromark-util-decode-string";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { Fragment, type ReactNode } from "react";
import type { Source } from "../api/contracts";
import { Files, Copy, Check } from "lucide-react";
import { Component, useMemo, useState } from "react";
class SafeMarkdown extends Component<
  { body: string; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? (
      <div className="whitespace-pre-wrap">{this.props.body}</div>
    ) : (
      this.props.children
    );
  }
}
import { Button } from "../components/ui/button";
type Props = { body: string; sources: Source[]; open: (s: Source) => void };
const tags = [
  "p",
  "h1",
  "h2",
  "h3",
  "h4",
  "h5",
  "h6",
  "strong",
  "em",
  "del",
  "ul",
  "ol",
  "li",
  "pre",
  "code",
  "blockquote",
  "table",
  "thead",
  "tr",
  "th",
  "tbody",
  "td",
  "hr",
  "br",
  "a",
  "span",
];
type Node = {
  type: string;
  tagName?: string;
  properties?: Record<string, string>;
  value?: string;
  children?: Node[];
  position?: { start: { offset?: number }; end: { offset?: number } };
};
// Mark only original, unescaped text ranges. Never reinterpret attributes as HTML.
function references(body: string, sources: Source[]) {
  function walk(node: Node) {
    if (!node.children || ["a", "code", "pre"].includes(node.tagName ?? ""))
      return;
    node.children = node.children.flatMap((child) => {
      if (child.type !== "text") {
        walk(child);
        return [child];
      }
      const a = child.position?.start.offset,
        b = child.position?.end.offset;
      if (a === undefined || b === undefined) return [child];
      const raw = body.slice(a, b);
      // Escapes or entities beside a real citation must not hide its button.
      const decoded = raw !== child.value;
      if (decoded && decodeString(raw) !== child.value) return [child];
      const text = (fragment: string) =>
        decoded ? decodeString(fragment) : fragment;
      const out: Node[] = [];
      let pos = 0;
      for (const match of citationMarkers(raw)) {
        if (!sources.some((s) => s.ref === match[1])) continue;
        if (match.index > pos)
          out.push({ type: "text", value: text(raw.slice(pos, match.index)) });
        out.push({
          type: "element",
          tagName: "span",
          properties: {},
          children: [{ type: "text", value: match[1] }],
        });
        pos = match.index + match[0].length;
      }
      if (pos === 0) return [child];
      return [...out, { type: "text", value: text(raw.slice(pos)) }];
    });
  }
  return () => walk;
}
function plain({ children }: { children?: ReactNode }) {
  return <Fragment>{children}</Fragment>;
}
export function Answer({ body, sources, open }: Props) {
  const [copy, setCopy] = useState("");
  const mismatch = useMemo(
    () => !matchesCitations(body, sources),
    [body, sources],
  );
  return (
    <div className="min-w-0">
      {mismatch ? (
        <>
          <div className="whitespace-pre-wrap">{body}</div>
          <small>来源暂无法核对</small>
        </>
      ) : (
        <div className="prose">
          <SafeMarkdown body={body}>
            <Markdown
              skipHtml
              allowedElements={tags}
              remarkPlugins={[gfm]}
              rehypePlugins={[references(body, sources)]}
              components={{
                a: plain,
                span: ({ children }) => {
                  const src = sources.find((s) => s.ref === children);
                  return src ? (
                    <button
                      type="button"
                      className="ref"
                      aria-label={"查看来源 " + src.ref}
                      onClick={() => open(src)}
                    >
                      {src.ref}
                    </button>
                  ) : (
                    <>{children}</>
                  );
                },
              }}
            >
              {body}
            </Markdown>
          </SafeMarkdown>
        </div>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-1 font-sans">
        {!mismatch && sources.length > 0 && (
          <Button variant="soft" size="sm" onClick={() => open(sources[0])}>
            <Files />
            {sources.length} 条来源
          </Button>
        )}
        {body === insufficient && !sources.length && (
          <small className="text-muted">证据不足</small>
        )}
        <Button
          variant="ghost"
          size="sm"
          aria-label="复制回答"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(body);
              setCopy("已复制");
            } catch {
              setCopy("请手动复制");
            }
          }}
        >
          {copy === "已复制" ? <Check /> : <Copy />}
          {copy}
        </Button>
      </div>
    </div>
  );
}
