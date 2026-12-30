import { area } from "../api/scope";
import { useQuery } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { health } from "../api/http";
import { Button } from "./ui/button";
export function useHealth() {
  return useQuery({
    queryKey: ["health", area],
    queryFn: health,
    staleTime: 10000,
  });
}
export function Health() {
  const { data, isError, isFetching, refetch } = useHealth();
  const state = isError
    ? "服务未连接"
    : !data
      ? "检查服务中"
      : !data.sessions_ready
        ? "会话不可用"
        : data.chat_ready
          ? "问答就绪"
          : "仅会话可用";
  return (
    <div className="flex items-center gap-1 text-xs">
      <span role="status" className="flex items-center gap-2">
        <span
          className={
            "size-2 rounded-full " +
            (isError
              ? "bg-red-700"
              : data?.chat_ready
                ? "bg-green-700"
                : "bg-amber-600")
          }
        />
        {state}
      </span>
      <Button
        variant="ghost"
        size="icon"
        disabled={isFetching}
        aria-label="重新检查服务"
        onClick={() => void refetch()}
      >
        <RefreshCw />
      </Button>
    </div>
  );
}
