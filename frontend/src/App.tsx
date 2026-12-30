import { web } from "./api/scope";
import { useState, useEffect, useLayoutEffect, useRef } from "react";
import { motion } from "motion/react";
import {
  ArrowDown,
  BookOpenText,
  PanelLeft,
  Plus,
  MessagesSquare,
  LibraryBig,
  NotebookPen,
  Layers3,
  RefreshCw,
} from "lucide-react";
import { Health, useHealth } from "./components/Health";
import { Button } from "./components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "./components/ui/dialog";
import { CreateSession } from "./components/Modal";
import { SourcePanel, type Selection } from "./components/SourcePanel";
import { useList, useHistory } from "./api/sessions";
import { Answer } from "./markdown/Answer";
import type { Session, Message } from "./api/contracts";
import { useChat } from "./chat/coordinator";
import { Activity, Composer, useActivity } from "./chat/slots";

function useWidth(min: number) {
  const [wide, set] = useState(() => innerWidth >= min);
  useEffect(() => {
    const check = () => set(innerWidth >= min);
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, [min]);
  return wide;
}
function Logo() {
  return (
    <div className="flex items-center gap-3 py-2">
      <div className="grid place-items-center rounded-xl bg-primary size-10 text-white">
        <LibraryBig size={23} />
      </div>
      <div>
        <strong className="tracking-widest text-lg">知简</strong>
        <div className="text-[10px] tracking-wider text-muted">
          KNOWLEDGE AGENT
        </div>
      </div>
    </div>
  );
}
export function App() {
  const h = useHealth(),
    ready = h.isError ? undefined : h.data,
    enabled = !!ready?.sessions_ready;
  const [current, choose] = useState<Session>(),
    [created, add] = useState<Session[]>([]);
  const [create, creating] = useState(false),
    [drawer, show] = useState(false);
  const [selection, set] = useState<Selection>(),
    focus = useRef<HTMLElement | null>(null);
  const desktop = useWidth(768),
    wide = useWidth(1200);
  const list = useList(enabled),
    activity = useActivity(ready);
  const all = Array.from(
    new Map(
      [
        ...created,
        ...(list.data?.pages.flatMap((p) => p.items) ?? []),
        ...activity.pending,
      ].map((s) => [s.session_id, s]),
    ).values(),
  );
  const unresolved = useChat(
    (s) =>
      Object.values(s.turns).find(
        (t) => t.phase === "paused" || t.phase === "checking",
      )?.sid,
  );
  const selected =
    current ??
    all.find((x) => x.session_id === unresolved) ??
    activity.pending[0] ??
    all[0];
  const sid = selected?.session_id ?? "";
  useEffect(() => {
    if (
      !current &&
      selected &&
      (!unresolved || unresolved === selected.session_id)
    )
      choose(selected);
  }, [current, selected, unresolved]);
  function select(s: Session) {
    choose(s);
    show(false);
    set(undefined);
  }
  const createNew = () => {
    show(false);
    creating(true);
  };
  const closeSource = () => {
    set(undefined);
    focus.current?.focus();
  };
  const open = (s: Selection) => {
    focus.current = document.activeElement as HTMLElement;
    set(s);
  };
  const side = (
    <nav
      className="flex h-full flex-col px-4 py-5 gap-5 bg-paper"
      aria-label="会话列表"
    >
      <Logo />
      <div
        className="flex gap-1 rounded-xl border border-line p-1 text-sm"
        aria-label="会话来源"
      >
        {([false, true] as const).map((mode) => (
          <a
            key={String(mode)}
            href={mode ? "/?scope=web" : "/"}
            aria-current={mode === web ? "true" : undefined}
            className={
              "flex-1 text-center rounded-lg py-2 " +
              (mode === web
                ? "bg-primary text-white"
                : "text-muted hover:bg-card")
            }
            onClick={(event) => {
              if (mode === web) event.preventDefault();
            }}
          >
            {mode ? "网页搜索" : "个人知识库"}
          </a>
        ))}
      </div>
      <Button disabled={!enabled} onClick={createNew}>
        <Plus />
        新建会话
      </Button>
      <div className="flex justify-between items-center pl-2 text-muted text-xs">
        历史会话
        <Button
          variant="ghost"
          size="icon"
          aria-label="刷新会话"
          disabled={!enabled}
          onClick={() => void list.refetch()}
        >
          <RefreshCw />
        </Button>
      </div>
      <div className="space-y-1 overflow-auto flex-1 -mt-4">
        {all.map((s) => (
          <button
            key={s.session_id}
            onClick={() => select(s)}
            aria-current={sid === s.session_id ? "page" : undefined}
            className="w-full flex text-left gap-3 px-3 py-3 rounded-xl hover:bg-black/5 aria-[current=page]:bg-peach aria-[current=page]:text-primary"
          >
            <MessagesSquare size={16} className="mt-1 shrink-0" />
            <div className="min-w-0">
              <div className="truncate font-medium text-sm">{s.title}</div>
              <small className="text-muted">
                {activity.label(s.session_id) ||
                  new Date(s.created_at).toLocaleString("zh-CN", {
                    month: "short",
                    day: "numeric",
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
              </small>
            </div>
          </button>
        ))}
        {list.isError ? (
          <Button
            variant="outline"
            onClick={() =>
              void (list.isFetchNextPageError
                ? list.fetchNextPage()
                : list.refetch())
            }
          >
            重新加载列表
          </Button>
        ) : list.hasNextPage ? (
          <Button
            variant="ghost"
            disabled={list.isFetching || !enabled}
            onClick={() => void list.fetchNextPage()}
          >
            加载更多
          </Button>
        ) : (
          !all.length && (
            <p className="p-3 text-xs text-muted">
              {list.isFetching
                ? "正在载入…"
                : enabled
                  ? "还没有会话"
                  : "等待连接"}
            </p>
          )
        )}
      </div>
      <div className="border-t border-line pt-4 text-xs flex items-center gap-2 text-muted">
        <Layers3 size={16} />
        {web ? "网页搜索 · 每轮独立" : "个人知识库 · 本机连接"}
      </div>
    </nav>
  );
  return (
    <div
      className="flex h-dvh overflow-hidden"
      onKeyDown={(e) => {
        if (e.key === "Escape" && wide && selection) closeSource();
      }}
    >
      {desktop ? (
        <aside className="w-[260px] shrink-0 border-r border-line">
          {side}
        </aside>
      ) : (
        <Dialog open={drawer} onOpenChange={show}>
          <DialogContent className="left-0 top-0 bottom-0 w-[min(86vw,300px)]">
            <DialogTitle className="sr-only">历史会话</DialogTitle>
            <DialogDescription className="sr-only">
              选择或创建会话
            </DialogDescription>
            {side}
          </DialogContent>
        </Dialog>
      )}
      <main className="flex-1 min-w-0 flex flex-col">
        <header className="h-16 sm:h-[72px] border-b border-line flex items-center justify-between px-3 sm:px-7 gap-2 shrink-0">
          {!desktop && (
            <Button
              size="icon"
              variant="ghost"
              aria-label="打开会话列表"
              onClick={() => show(true)}
            >
              <PanelLeft />
            </Button>
          )}
          <h1 className="truncate font-semibold flex-1">
            {selected?.title ?? (web ? "网页搜索" : "个人知识库")}
          </h1>
          <Health />
        </header>
        {location.port === "5186" && (
          <div className="text-xs text-center bg-peach text-primary py-1.5">
            合成演示 · 未连接个人知识库
          </div>
        )}
        {!ready?.chat_ready && (
          <div
            className="px-4 py-2 text-center text-xs bg-paper text-muted"
            role="status"
          >
            {h.isError
              ? web
                ? "网页模式不可用，请检查服务版本与连接"
                : "无法连接本机服务，请检查后重新连接"
              : !ready
                ? "正在检查服务…"
                : !enabled
                  ? "会话服务不可用"
                  : ready.code === "WEB_SEARCH_NOT_READY"
                    ? "可查看网页历史，搜索服务未启用"
                    : ready.code === "REMOTE_CONTEXT_DENIED"
                      ? "可查看历史，问答未启用"
                      : "问答暂不可用，请检查服务配置"}
          </div>
        )}
        {selected ? (
          <>
            <Thread key={sid} sid={sid} enabled={enabled} open={open} />
            <Composer
              title={selected.title}
              key={"composer" + sid}
              sid={sid}
              ready={ready}
            />
          </>
        ) : (
          <div className="flex-1 flex items-center justify-center p-6">
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              className="max-w-md text-center"
            >
              <BookOpenText
                size={48}
                strokeWidth={1.3}
                className="mx-auto mb-6 text-primary"
              />
              <h2 className="font-serif text-3xl font-semibold">
                从一个问题开始
              </h2>
              <p className="my-5 text-muted text-sm leading-7">
                {web
                  ? "每轮只搜索当前问题，可通过引用查看网页摘要。"
                  : "在个人知识库中查找答案，沿着引用回到资料摘录。"}
              </p>
              <Button onClick={createNew} disabled={!enabled}>
                <NotebookPen />
                创建第一个会话
              </Button>
            </motion.div>
          </div>
        )}
      </main>
      {selection && (
        <SourcePanel selection={selection} close={closeSource} wide={wide} />
      )}
      {create && (
        <CreateSession
          enabled={enabled}
          close={() => creating(false)}
          done={(s) => {
            creating(false);
            select(s);
            add((old) => [
              s,
              ...old.filter((o) => o.session_id !== s.session_id),
            ]);
            void list.refetch();
          }}
        />
      )}
    </div>
  );
}

function Thread({
  sid,
  enabled,
  open,
}: {
  sid: string;
  enabled: boolean;
  open: (s: Selection) => void;
}) {
  const q = useHistory(sid, enabled);
  const items = Array.from(
    new Map(
      q.data?.pages.flatMap((p) => p.items).map((m) => [m.message_id, m]),
    ).values(),
  ).sort((a, b) => a.seq - b.seq);
  const pending = useChat((s) => s.turns[sid]);
  const target = pending?.result;
  useEffect(() => {
    if (
      enabled &&
      target &&
      !pending?.query &&
      q.hasNextPage &&
      !q.isFetching &&
      !q.isError &&
      (q.data?.pages.length ?? 0) < 3 &&
      !items.some((m) => m.message_id === target.user_message_id) &&
      items[0]?.turn_no > target.turn_no
    )
      void q.fetchNextPage();
  }, [enabled, target, pending, q, items]);
  const viewport = useRef<HTMLDivElement>(null),
    content = useRef<HTMLDivElement>(null),
    tail = useRef(true),
    [away, set] = useState(false);
  const anchor = useRef<{ height: number; y: number } | null>(null);
  useLayoutEffect(() => {
    const box = viewport.current!,
      observer = new ResizeObserver(() => {
        if (tail.current && !anchor.current) box.scrollTop = box.scrollHeight;
      });
    observer.observe(content.current!);
    return () => observer.disconnect();
  }, []);
  useLayoutEffect(() => {
    if (!q.isFetchingNextPage && anchor.current) {
      const box = viewport.current!;
      box.scrollTop =
        anchor.current.y + box.scrollHeight - anchor.current.height;
      anchor.current = null;
    }
  }, [q.isFetchingNextPage, q.data]);
  function earlier() {
    const box = viewport.current!;
    anchor.current = { height: box.scrollHeight, y: box.scrollTop };
    void q.fetchNextPage();
  }
  return (
    <div className="relative flex-1 min-h-0">
      <div
        ref={viewport}
        className="h-full overflow-y-auto [overflow-anchor:none]"
        onScroll={(e) => {
          const box = e.currentTarget;
          tail.current =
            box.scrollHeight - box.scrollTop - box.clientHeight < 70;
          set(!tail.current);
        }}
      >
        <div
          ref={content}
          className="max-w-[808px] mx-auto px-5 sm:px-7 py-7 space-y-7"
        >
          {q.isError ? (
            <Button
              disabled={!enabled}
              variant="outline"
              onClick={() =>
                q.isFetchNextPageError ? earlier() : void q.refetch()
              }
            >
              历史读取失败，重试
            </Button>
          ) : q.hasNextPage ? (
            <Button
              variant="ghost"
              disabled={q.isFetching || !enabled}
              onClick={earlier}
            >
              加载更早消息
            </Button>
          ) : q.isLoading ? (
            <p>正在加载历史…</p>
          ) : (
            !items.length &&
            !pending && (
              <div className="text-center text-muted text-sm my-6">
                本会话还没有已保存的问答
              </div>
            )
          )}
          {items.map((m: Message) =>
            m.role === "user" ? (
              <div className="question" key={m.message_id}>
                {m.content}
              </div>
            ) : (
              <article key={m.message_id} className="break-words">
                <div className="flex gap-2 text-sm items-center font-semibold mb-3">
                  <LibraryBig size={17} className="text-primary" />
                  知简
                </div>
                <Answer
                  body={m.content}
                  sources={m.sources}
                  open={(s) => open({ sources: m.sources, ref: s.ref })}
                />
              </article>
            ),
          )}
          <Activity sid={sid} items={items} open={open} />
        </div>
      </div>
      {away && (
        <Button
          className="absolute bottom-3 left-1/2 -translate-x-1/2 shadow-sm"
          variant="outline"
          size="sm"
          onClick={() => {
            tail.current = true;
            viewport.current!.scrollTop = viewport.current!.scrollHeight;
          }}
        >
          <ArrowDown />
          回到最新
        </Button>
      )}
    </div>
  );
}
