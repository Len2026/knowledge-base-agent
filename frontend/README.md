# 知简 · Knowledge Agent Web

个人知识库的本机工作区。后端启动和界面预览见[主 README](../README.md#知简前端工作区)。

## 构建和检查

选择 Node 24 与 npm 11。使用 `npm ci --no-audit --no-fund` 恢复独立锁文件，然后运行 `npm run lint`、`npm run typecheck`、`npm test`、`npm run build`。不要从前端加载仓库根 .env，不把密钥写入客户端。

浏览器测试用 `npm run test:e2e`。先准备 Playwright Chromium 或设置 `KA_CHROMIUM`。渲染构建预览的测试另设置 `KA_PREVIEW=1`。演示先启动 `node tests/wire/service.mjs`，再另开终端运行 `npm run preview -- --mode synthetic`，访问 http://127.0.0.1:5186 。
 
## 本机边界

普通开发或预览分别使用 `npm run dev` 或 `npm run preview`，只能访问 http://127.0.0.1:5173 。会向同机的 8000 端口读取数据，需要有权访问该服务。不要暴露给局域网。`server/bridge.ts` 仅转发指定路径。FastAPI 保持原样，前端不托管数据库或模型。

提问必须逐次确认，身份索引按标签页暂存。状态未知先按原键查，不自动重发。关闭标签页可能导致无法再查失败问题，原问题与草稿不会写入浏览器存储。遇到连接问题先检查服务状态。合成验收与真实个人库问答必须分开。

## 依赖

React、TypeScript、Vite、Tailwind、Motion、Lucide、TanStack Query、Zustand、Zod。组件目录包含按本项目调整的 shadcn/ui 源码，保留 `SHADCN-LICENSE.md`。前端测试与 Python 环境各自管理。
