import { web, limit } from "../api/scope";
import { useEffect, useState, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ArrowUp, ShieldCheck, Square } from "lucide-react";
import { motion } from "motion/react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "../components/ui/dialog";
import { Button } from "../components/ui/button";
import {
  type Ready,
  type Message,
  valid,
  strip,
  chars,
} from "../api/contracts";
import { type Selection } from "../components/SourcePanel";
import { Answer } from "../markdown/Answer";
import {
  active,
  availability,
  capacity,
  check,
  confirmOnce,
  draft,
  forget,
  propose,
  sending,
  stop,
  useChat,
  type Proposal,
  type Turn,
} from "./coordinator";
const labels: Record<Turn["phase"], string> = {
  sending: "正在发送",
  accepted: "已受理，正在准备检索",
  replay: "正在读取已保存的回答",
  search: web ? "正在搜索公开网页" : "正在检索知识库",
  hits: "检索完成，正在整理回答",
  no_evidence: "未找到可用证据，正在确认结果",
  receiving: "正在接收已保存的回答",
  checking: "正在核对原请求",
  paused: "待核对",
  missing: "未找到请求",
  retry: "可重试",
  failed: "本次提问失败",
  blocked: "未能发送",
  saved: "已保存",
};
export function useActivity(ready?: Ready) {
  const client = useQueryClient();
  const pending = useChat((s) => s.restored),
    turns = useChat((s) => s.turns);
  useEffect(() => {
    availability(ready, (sid) => {
      if (sid) void client.invalidateQueries({ queryKey: ["history", sid] });
      else {
        void client.invalidateQueries({ queryKey: ["health"] });
        void client.invalidateQueries({ queryKey: ["sessions"] });
      }
    });
  }, [client, ready]);
  useEffect(() => {
    const resume = () =>
      void client.invalidateQueries({ queryKey: ["health"] });
    window.addEventListener("online", resume);
    return () => window.removeEventListener("online", resume);
  }, [client]);
  return {
    pending,
    label: (sid: string) =>
      turns[sid] && turns[sid].phase !== "saved"
        ? labels[turns[sid].phase]
        : "",
  };
}
export function Activity({
  sid,
  items,
  open,
}: {
  sid: string;
  items: Message[];
  open: (s: Selection) => void;
}) {
  const t = useChat((s) => s.turns[sid]);
  if (!t) return null;
  const r = t.result,
    found = items.find((m) => m.request_id === t.rid && m.role === "assistant");
  if (
    found &&
    r &&
    (found.message_id !== r.assistant_message_id ||
      found.content !== r.answer ||
      found.turn_no !== r.turn_no ||
      found.seq !== r.assistant_seq ||
      JSON.stringify(found.sources) !== JSON.stringify(r.sources) ||
      !items.some(
        (m) =>
          m.request_id === t.rid &&
          m.message_id === r.user_message_id &&
          m.role === "user" &&
          m.seq === r.user_seq &&
          (!t.query || m.content === t.query),
      ))
  )
    return <p role="alert">结果与历史不一致，请重新加载历史。</p>;
  if (found && r) return t.replay ? <small>已回放</small> : null;
  if (r)
    return (
      <>
        {t.query ? (
          <p className="question">{t.query}</p>
        ) : (
          <p className="text-sm text-muted">
            正在同步原问题，如未显示请加载更早消息。
          </p>
        )}
        <Answer
          body={r.answer}
          sources={r.sources}
          open={(s) => open({ sources: r.sources, ref: s.ref })}
        />
      </>
    );
  return (
    <section className="space-y-4">
      {!found && t.query && active(t) && (
        <div className="question">{t.query}</div>
      )}
      <div
        className="flex flex-wrap items-center gap-3 text-sm text-muted"
        role="status"
      >
        <motion.span
          key={t.phase}
          initial={{ opacity: 0.3 }}
          animate={{ opacity: 1 }}
        >
          {t.reason || labels[t.phase]}
        </motion.span>
        {sending(t) && (
          <Button
            variant="outline"
            size="sm"
            title="服务端可能已提交，停止接收后会查询结果"
            onClick={() => stop(sid)}
          >
            <Square />
            停止接收
          </Button>
        )}
        {active(t) && !sending(t) && (
          <Button variant="outline" size="sm" onClick={() => void check(sid)}>
            再次查询
          </Button>
        )}
        {t.phase === "missing" && (
          <Button variant="ghost" size="sm" onClick={() => forget(sid)}>
            已核对历史，结束本地跟踪
          </Button>
        )}
        {!active(t) && t.query && t.phase === "failed" && (
          <Button
            variant="outline"
            size="sm"
            onClick={() => draft(sid, t.query!)}
          >
            恢复为草稿
          </Button>
        )}
      </div>
      {!found && t.text && (
        <div aria-live="off" className="whitespace-pre-wrap break-words">
          {t.text}
        </div>
      )}
    </section>
  );
}
export function Composer({
  sid,
  ready,
  title,
}: {
  sid: string;
  ready?: Ready;
  title: string;
}) {
  const turns = useChat((s) => s.turns),
    t = turns[sid],
    storage = useChat((s) => s.storage);
  const value = useChat((s) => s.drafts[sid] ?? "");
  const [intent, ask] = useState<Proposal>(),
    cancel = useRef<HTMLButtonElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const blocked = !ready?.chat_ready || active(t) || capacity(turns);
  const disabled = blocked || !valid(value, limit);
  function dismiss() {
    ask(undefined);
    requestAnimationFrame(() => input.current?.focus());
  }
  useEffect(() => {
    if (blocked) ask(undefined);
  }, [blocked]);
  return (
    <div className="mx-auto w-full max-w-[808px] px-4 sm:px-7 pb-3 pt-2">
      {t?.phase === "retry" && (
        <Button
          disabled={blocked}
          variant="soft"
          size="sm"
          className="mb-2"
          onClick={() => ask(propose(sid, true))}
        >
          按原请求重试
        </Button>
      )}
      {!storage && (
        <p className="text-xs text-primary">
          标签页存储不可用，刷新后可能无法核对请求。
        </p>
      )}
      <div className="rounded-2xl border border-line bg-card p-3 shadow-[0_3px_20px_#4135120a] focus-within:border-primary">
        <textarea
          aria-label="输入问题"
          rows={2}
          ref={input}
          placeholder={
            ready?.chat_ready
              ? web
                ? "输入完整的网页搜索问题…"
                : "向个人知识库提问…"
              : "问答尚未启用"
          }
          value={value}
          disabled={!ready?.chat_ready || active(t)}
          className="w-full max-h-40 resize-none p-1 text-[15px] focus-visible:outline-none"
          onChange={(e) => draft(sid, e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing &&
              e.keyCode !== 229
            ) {
              e.preventDefault();
              if (!disabled && !e.repeat) ask(propose(sid));
            }
          }}
        />
        <div className="flex items-center gap-3 text-xs text-muted">
          <span className="flex items-center gap-1 mr-auto">
            <ShieldCheck size={15} />
            {capacity(turns) && !active(t)
              ? "并发已满，请等待"
              : "逐次确认外发"}
          </span>
          <span className={value && !valid(value, limit) ? "text-primary" : ""}>
            {chars(strip(value))} / {limit}
          </span>
          <Button
            size="icon"
            disabled={disabled}
            aria-label="发送问题"
            onClick={() => ask(propose(sid))}
          >
            <ArrowUp />
          </Button>
        </div>
      </div>
      <p className="text-center text-xs text-muted mt-2">
        {web
          ? "仅发送当前问题，不附带历史或个人库资料。"
          : "回答提交后分块显示，请结合引用核对内容。"}
      </p>
      {intent && (
        <Dialog open onOpenChange={(v) => !v && dismiss()}>
          <DialogContent
            onOpenAutoFocus={(e) => {
              e.preventDefault();
              cancel.current?.focus();
            }}
          >
            <DialogTitle className="font-semibold text-lg">
              确认本次外发
            </DialogTitle>
            <p className="text-muted text-sm truncate my-3">会话 · {title}</p>
            <blockquote className="bg-paper rounded-lg p-3 max-h-40 overflow-y-auto whitespace-pre-wrap break-words">
              {intent.query}
            </blockquote>
            <DialogDescription className="text-sm my-5 text-muted leading-6">
              {web
                ? "将以上完整问题发送给 Tavily 和当前远程模型，并将搜索标题与摘要发送给模型。不会附带历史或个人库资料。可能产生费用，仅同意本次发送。"
                : "将本次问题、必要的历史对话（最多 6 轮、共 6000 字符）及检索到的资料片段发送给服务端配置的远程模型，可能产生费用。仅授权本次发送。"}
            </DialogDescription>
            <div className="flex justify-end gap-2">
              <Button ref={cancel} variant="outline" onClick={dismiss}>
                取消
              </Button>
              <Button
                disabled={blocked}
                onClick={() => {
                  dismiss();
                  void confirmOnce(intent);
                }}
              >
                {web ? "同意并搜索一次" : "确认并发送一次"}
              </Button>
            </div>
          </DialogContent>
        </Dialog>
      )}
    </div>
  );
}
