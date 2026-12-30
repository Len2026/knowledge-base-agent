# 知简 · Knowledge Agent Web

个人知识库的本机工作区。后端启动和界面预览见[主 README](../README.md#知简前端工作区)。

## 构建和检查

选择 Node 24 与 npm 11。使用 `npm ci --no-audit --no-fund` 恢复独立锁文件，然后运行 `npm run lint`、`npm run typecheck`、`npm test`、`npm run build`。不要从前端加载仓库根 .env，不把密钥写入客户端。

浏览器测试用 `npm run test:e2e`。先准备 Playwright Chromium 或设置 `KA_CHROMIUM`。渲染构建预览的测试另设置 `KA_PREVIEW=1`。演示先启动 `node tests/wire/service.mjs`，再另开终端运行 `npm run preview -- --mode synthetic`，访问 http://127.0.0.1:5186 。
 
## 本机边界

普通开发或预览分别使用 `npm run dev` 或 `npm run preview`，只能访问 http://127.0.0.1:5173 。会向同机的 8000 端口读取数据，需要有权访问该服务。不要暴露给局域网。`server/bridge.ts` 仅转发指定路径。FastAPI 保持原样，前端不托管数据库或模型。

提问必须逐次确认，身份索引按标签页暂存。状态未知先按原键查，不自动重发。关闭标签页可能导致无法再查失败问题，原问题与草稿不会写入浏览器存储。遇到连接问题先检查服务状态。合成验收与真实个人库问答必须分开。

## 网页工作区

从侧栏进入 `/?scope=web`，再新建网页会话。默认工作区仍是个人知识库。切换工作区会重新加载页面，草稿和授权不会转移。两个范围的待回查键分开，仅保留会话和请求标识。断线后回到原范围查状态，不自动降级到个人库。

网页模式每轮独立。问题去除首尾空白后限 256 个码点，确认前请核对全文。严禁在 Vite 环境配置搜索密钥。仅在单独获准时确认发送。打开来源面板不会访问外站，主动点外链会离开本站并访问第三方。详情见[服务端说明](../README.md#74-公开网页搜索)。

前端专项使用合成网络响应，在本目录运行 `npm test -- tests/unit/web.test.ts` 和 `npm run test:e2e -- tests/e2e/web.spec.ts`。手动演示服务只用于原工作区，网页场景由浏览器测试拦截。

## 依赖

React、TypeScript、Vite、Tailwind、Motion、Lucide、TanStack Query、Zustand、Zod。组件目录包含按本项目调整的 shadcn/ui 源码，保留 `SHADCN-LICENSE.md`。前端测试与 Python 环境各自管理。
