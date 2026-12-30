import { safeSource } from "../api/scope";
import { useEffect, useRef } from "react";
import { motion } from "motion/react";
import type { Source } from "../api/contracts";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "./ui/dialog";
import { X } from "lucide-react";
export type Selection = { sources: Source[]; ref: string };
export function SourcePanel({
  selection,
  close,
  wide,
}: {
  selection: Selection;
  close: () => void;
  wide: boolean;
}) {
  const target = useRef<HTMLElement>(null);
  useEffect(() => {
    target.current?.focus();
    target.current?.scrollIntoView?.({ block: "nearest" });
  }, [selection, wide]);
  const list = selection.sources.map((s) => (
    <article
      tabIndex={-1}
      key={s.ref}
      ref={s.ref === selection.ref ? target : null}
      className="rounded-xl border border-line p-4 my-4 bg-card break-words"
    >
      <h3 className="text-sm font-semibold">
        <span className="text-primary mr-2">{s.ref}</span>
        {"kind" in s ? s.title : s.file_name}
      </h3>
      <p className="text-xs text-muted my-2">
        {"kind" in s ? (
          <>
            {safeSource(s.url) && (
              <a
                href={s.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary underline break-all"
              >
                {new URL(s.url).hostname} ↗
              </a>
            )}
            <time className="block mt-1" dateTime={s.retrieved_at}>
              检索于 {new Date(s.retrieved_at).toLocaleString()}
            </time>
          </>
        ) : (
          <>
            {s.section && s.section + " · "}第 {s.start_line}–{s.end_line} 行
          </>
        )}
      </p>
      <blockquote className="whitespace-pre-wrap text-sm leading-6">
        {s.excerpt}
      </blockquote>
    </article>
  ));
  if (wide)
    return (
      <motion.aside
        initial={{ opacity: 0, x: 10 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ duration: 0.18 }}
        className="w-[330px] shrink-0 overflow-auto bg-paper p-5 border-l border-line"
      >
        <button aria-label="关闭来源" className="float-right" onClick={close}>
          <X size={18} />
        </button>
        <h2 className="font-semibold">引用来源</h2>
        {list}
      </motion.aside>
    );
  return (
    <Dialog open onOpenChange={(v) => !v && close()}>
      <DialogContent className="bottom-0 inset-x-0 p-5 rounded-t-2xl max-h-[80dvh] overflow-auto">
        <DialogTitle>引用来源</DialogTitle>
        <DialogDescription className="sr-only">
          当前回答的证据摘录
        </DialogDescription>
        {list}
      </DialogContent>
    </Dialog>
  );
}
