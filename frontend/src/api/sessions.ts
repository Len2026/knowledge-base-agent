import { area } from "./scope";
import { useInfiniteQuery } from "@tanstack/react-query";
import { read, ApiError } from "./http";
import * as c from "./contracts";
export const root = "/api/v1/sessions";
export const one = (sid: string) => root + "/" + c.id.parse(sid);
export const getSession = async (sid: string) => {
  const item = await read(one(sid), c.session);
  if (item.session_id !== sid) throw new ApiError(0);
  return item;
};
export const getPage = (sid: string, before: number | null = null) =>
  read(
    one(sid) +
      "/messages?limit_turns=20" +
      (before ? "&before_turn=" + before : ""),
    c.history,
  );
export const create = (creation_id: string, title: string) =>
  read(root, c.session, { creation_id, ...(title ? { title } : {}) });
export function useList(enabled: boolean) {
  return useInfiniteQuery({
    queryKey: ["sessions", area],
    enabled,
    initialPageParam: null as null | string,
    queryFn: ({ pageParam }) =>
      read(
        root +
          "?limit=20" +
          (pageParam ? "&cursor=" + encodeURIComponent(pageParam) : ""),
        c.sessions,
      ),
    getNextPageParam: (p) => p.next_cursor,
  });
}
export function useHistory(sid: string, enabled: boolean) {
  return useInfiniteQuery({
    queryKey: ["history", sid, area],
    enabled: enabled && !!sid,
    initialPageParam: null as null | number,
    queryFn: ({ pageParam }) => getPage(sid, pageParam),
    getNextPageParam: (p) => p.next_before_turn,
  });
}
