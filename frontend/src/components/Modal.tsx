import { web } from "../api/scope";
import { useState, useRef } from "react";
import { Button } from "./ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "./ui/dialog";
import { chars, strip, valid, type Session } from "../api/contracts";
import { create } from "../api/sessions";
export function CreateSession({
  close,
  done,
  enabled,
}: {
  close: () => void;
  done: (s: Session) => void;
  enabled: boolean;
}) {
  const [title, set] = useState(""),
    [busy, wait] = useState(false),
    [error, fail] = useState(false);
  const pending = useRef<{ key: string; title: string } | null>(null);
  const clean = strip(title),
    ok = enabled && (!clean || valid(clean, 80));
  async function submit() {
    if (!ok || busy) return;
    wait(true);
    if (pending.current?.title !== clean)
      pending.current = { key: crypto.randomUUID(), title: clean };
    try {
      done(await create(pending.current.key, clean));
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  return (
    <Dialog
      open
      onOpenChange={(v) => {
        if (!v && !busy) close();
      }}
    >
      <DialogContent>
        <DialogTitle className="text-lg font-bold">新建会话</DialogTitle>
        <DialogDescription className="mt-2 text-sm text-muted">
          {web ? "网页搜索会话，每轮独立。" : "个人知识库会话。"}
          来源创建后固定。标题可选，留空将使用“新会话”。
        </DialogDescription>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <input
            aria-label="会话标题"
            placeholder="例如，向量检索笔记"
            className="w-full border border-line rounded-lg p-3 mt-5"
            value={title}
            disabled={busy}
            onChange={(e) => set(e.target.value)}
          />
          <div className="text-right text-xs my-2">{chars(clean)} / 80</div>
          {error && (
            <p role="alert" className="text-primary text-sm">
              创建结果未确认。保持原标题可用原键重试，关闭前请先核对列表。
            </p>
          )}
          <div className="flex justify-end mt-5 gap-2">
            <DialogClose asChild>
              <Button type="button" disabled={busy} variant="outline">
                取消
              </Button>
            </DialogClose>
            <Button type="submit" disabled={busy || !ok}>
              {busy
                ? "创建中…"
                : error && pending.current?.title === clean
                  ? "按原请求重试"
                  : "创建"}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
