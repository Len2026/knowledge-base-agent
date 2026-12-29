import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";
import { fileURLToPath } from "node:url";
import { localApi } from "./server/bridge";
export default defineConfig(({ mode }) => {
  const synthetic = mode === "synthetic";
  const port = synthetic ? 5186 : 5173;
  const options = {
    host: "127.0.0.1",
    port,
    strictPort: true,
    cors: false as const,
    headers: {
      "Referrer-Policy": "no-referrer",
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
      "Cache-Control": "no-store",
    },
  };
  return {
    envDir: false,
    resolve: {
      alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
    },
    plugins: [react(), tailwind(), localApi(port, synthetic ? 18186 : 8000)],
    server: { ...options, fs: { strict: true, allow: [process.cwd()] } },
    preview: options,
    build: { sourcemap: false },
    logLevel: "error" as const,
  };
});
