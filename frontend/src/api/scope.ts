// 范围在页面生命周期内固定。导航后重新创建 Store、缓存及授权意图。
export const web =
  typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).get("scope") === "web";
export const area = web ? "web" : "knowledge";
export const limit = web ? 256 : 2000;
export const insufficient = web
  ? "当前网页搜索结果没有足够依据回答这个问题。"
  : "当前知识库没有足够依据回答这个问题。";
export function scoped(path: string) {
  return web && path !== "/health/live"
    ? path + (path.includes("?") ? "&" : "?") + "scope=web"
    : path;
}
export function safeSource(value: string) {
  try {
    const u = new URL(value);
    const host = u.hostname;
    if (
      u.protocol !== "https:" ||
      u.password ||
      u.username ||
      u.port ||
      u.hash ||
      !value.startsWith("https://" + host + "/") ||
      !/^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$/.test(
        host,
      ) ||
      /\.(local|localhost|internal|lan|home|arpa|onion|localdomain)$/.test(
        host,
      ) ||
      /[\\\s\p{Cc}\p{Cf}]/u.test(value)
    )
      return false;
    let test = value;
    for (let i = 0; i < 3; i++) {
      if (
        /[\\\p{Cc}\p{Cf}]/u.test(test) ||
        /[?&](?:token|sig|signature|access_token|api[_-]?key|x-amz-signature|x-goog-signature|auth|password|secret)=/i.test(
          test,
        )
      )
        return false;
      const decoded = decodeURIComponent(test);
      if (decoded === test) return true;
      test = decoded;
    }
    return false;
  } catch {
    return false;
  }
}
