import { defineConfig } from "@playwright/test";
const preview = process.env.KA_PREVIEW === "1";
export default defineConfig({
  testDir: "tests/e2e",
  workers: 1,
  retries: 0,
  timeout: 35000,
  expect: { timeout: 8000 },
  use: {
    baseURL: "http://127.0.0.1:5186",
    locale: "zh-CN",
    reducedMotion: "reduce",
    trace: "off",
    screenshot: "off",
    video: "off",
    launchOptions: { executablePath: process.env.KA_CHROMIUM || undefined },
  },
  webServer: [
    {
      command: "node tests/wire/service.mjs",
      url: "http://127.0.0.1:18186/health/live",
      reuseExistingServer: false,
    },
    {
      command: preview
        ? "npm run preview -- --mode synthetic"
        : "npm run dev -- --mode synthetic",
      url: "http://127.0.0.1:5186/health/live",
      reuseExistingServer: false,
      timeout: 60000,
    },
  ],
});
