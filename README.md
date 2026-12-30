# Knowledge Base Agent

[English](README.en.md) | 简体中文

知简是一款在本机运行的问答工作区。你可以向个人笔记提问，也可以单独开一个网页会话查公开资料。回答中的 `[S1]` 至 `[S5]` 可直接定位到文档片段或网页摘要。

[界面预览](#知简前端工作区) · [系统架构](#系统架构) · [快速开始](#快速开始) · [个人库发布](#阶段-71--个人知识库发布与校准) · [网页搜索](#74-公开网页搜索)

> **0.1.0 · `stage-7.4-complete`**　默认只启用本机会话与回查。远程问答和网页搜索需要启动开关及每次发送前的确认。

## 知简前端工作区

**个人知识库**　同一会话可连续提问。图中，笔记无法回答 pandas 问题时，知简提示证据不足。回答 `break` 和 `continue` 的区别时，正文标出了三条来源。

![个人知识库中一次证据不足的拒答和一次带三条引用的回答](docs/images/frontend-workspace.png)

**网页搜索**　先在侧栏切换来源，再新建会话。点击图中的 `[S5]` 可以核对 Python 装饰器的资料标题、域名、检索时间和摘要。只有主动点击外链才会访问原网站。

![网页搜索回答 Python 装饰器问题，右侧显示对应的网页来源](docs/images/web_search.png)

## 系统架构

```mermaid
flowchart TD
    UI["知简 · React + Vite"] -->|JSON / SSE| API["FastAPI"]
    API --> Chat["ChatService · 授权、幂等、并发"]
    Chat <--> Mongo[("MongoDB · 会话与问答轮次")]
    Chat -->|新请求| Agent["KnowledgeAgent · LangGraph"]
    Agent <--> Model["DeepSeek / Qwen"]
    Agent -.-> SQLite[("可选 SQLite · 图边界")]
    Agent -->|个人库会话| KB["knowledge_search"]
    Agent -->|网页会话| Web["web_search"]
    KB --> Local["BGE-M3 · Milvus · BGE 重排"]
    Web --> Remote["Tavily Search"]
```

一个会话只用一种来源。服务端按会话范围指定工具，个人库证据不足时不会自动联网。网页搜索只使用本轮确认的问题。两类会话共享同一张图和两个在途名额，同一会话一次只处理一轮。

模型生成完整回答后，服务端校验引用并确认 MongoDB 提交，再通过 JSON 返回或按 SSE 分块发送正文。断线后前端按原请求回查。SQLite 只记录图执行边界，重启后不续答。

## 当前已实现功能

- [x] 应用配置管理、统一异常体系与日志系统
- [x] Agent 基础接口定义
- [x] DeepSeek 与 Qwen 统一 LLM 调用
- [x] 同步、异步及多轮消息调用
- [x] 结构化工具定义与严格参数校验
- [x] ToolRegistry 工具注册与查找
- [x] 模型工具绑定与 Runnable 类型兼容
- [x] ToolExecutor 工具执行与结果封装
- [x] SingleToolRunner 单工具调用闭环
- [x] 真实 Tool Calling 证据链验证
- [x] 分轮及累计 Token 用量统计
- [x] AgentState 状态定义与消息 Reducer
- [x] Agent/Tools 异步节点、条件路由与调用次数限制
- [x] 基于 LangGraph StateGraph 的单 Agent 循环工作流
- [x] KnowledgeAgent 统一异步执行入口与最终状态、回答校验
- [x] 同一 Agent 实例的顺序与并发请求状态隔离
- [x] DeepSeek/Qwen 真实 Agent 验证与 AE1–AE7 工具调用证据链
- [x] HTTP 协议边界至 AgentResult 的阶段集成测试
- [x] 单文件导入、MongoDB 状态管理、指纹去重、失败重试和本地 Manifest V1 产物校验
- [x] 结构化切片、双模型检索、索引发布与回滚、引用回填和隔离评测
- [x] 本机 FastAPI、业务会话与消息持久化、幂等回放和挂起轮次恢复
- [x] 业务档受控构建、私有题集锚点、不可变校准包和原子切版
- [x] SSE 与可选的 SQLite 图边界检查点
- [x] 知简前端工作区、逐次授权、引用面板与断线回查
- [x] 固定会话来源、Tavily 网页搜索与 SSE v2
- [x] 自动化测试与工程质量检查

## 技术栈

| 分类 | 技术 |
|---|---|
| 开发语言 | Python 3.11 |
| 依赖管理 | uv |
| LLM 应用框架 | LangChain |
| Agent 编排框架 | LangGraph（StateGraph 单 Agent 循环） |
| 模型提供商 | DeepSeek、Qwen |
| 数据校验 | Pydantic |
| HTTP 客户端 | httpx、httpx2 |
| API 框架 | FastAPI、Uvicorn 0.57.0 |
| 前端 | React、TypeScript、Vite、shadcn/ui、Motion、Lucide |
| 网页搜索 | Tavily Search API |
| 业务数据库 | MongoDB（文档、会话、问答轮次） |
| 图检查点 | langgraph-checkpoint-sqlite 3.2.0, aiosqlite 0.22.1 |
| 向量数据库 | Milvus 2.5.5，PyMilvus 3.0.4 |
| 自动化测试 | pytest |
| 代码质量 | Ruff、mypy |

## 项目结构

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Agent 接口、状态、节点、路由、编译图与统一入口
│   ├── config/         # 应用配置管理
│   ├── api/            # 本机路由、请求响应模型与错误映射
│   ├── bootstrap/      # 检索 Agent 装配和会话资源生命周期
│   ├── conversations/  # 会话仓储、历史窗口和对话服务
│   ├── core/           # 异常与日志等基础设施
│   ├── documents/      # 文档模型、仓储、解析器、本地存储与导入服务
│   ├── integrations/   # MinerU, BGE, Milvus, Tavily
│   ├── llm/            # LLM 模型工厂与统一调用层
│   ├── retrieval/      # 切片、索引、查询和评测
│   └── tools/          # 工具注册、执行与调用闭环
├── frontend/           # 知简工作区、本机代理与浏览器测试
├── eval/stage5b/       # Qinghe corpus, development and fixed questions
├── scripts/            # 导入、检索、服务启动、隔离验收与恢复
├── test/               # 单元、图级与阶段集成测试
├── .env.example        # 环境变量配置示例
├── main.py             # 应用初始化入口
├── pyproject.toml      # 项目配置与依赖声明
└── uv.lock             # 依赖锁文件
```

## Agent 工作流

```mermaid
flowchart TD
    A([START]) --> B[Agent 节点]
    B --> C{条件路由}
    C -->|合法工具请求| D[Tools 节点]
    D --> B
    C -->|普通回答| E([END])
```

`KnowledgeAgent(client, executor)` 复用编译图。`await agent.run(context)` 接收 `AgentContext`，返回 `AgentResult`。服务层将可选的 `history` 传入本轮独立状态。业务历史保存在 MongoDB，图默认关闭 Checkpointer，可按 7.3 显式开启。

| 运行约束 | 当前值 |
|---|---:|
| `MAX_LLM_CALLS` | 2 |
| `MAX_TOOL_CALLS` | 1 |
| `GRAPH_RECURSION_LIMIT` | 8 |

上图表示通用节点路由。V2 问答首轮强制调用指定工具，首轮直接回答会返回 502。正常路径执行一次工具、调用两次模型。只有通过校验且实际引用的证据会进入 `AgentResult.sources`。证据不足时拒答并返回空来源列表。

## 快速开始

以下以 PowerShell 7 为例。想先看界面且没有数据库时，可直接使用下方的[合成演示](#合成演示)。已安装依赖并激活索引时，可直接看[启动后端](#启动后端)。

### 安装与配置

准备 Git、Python 3.11 和 uv。前端推荐 Node.js 24 与 npm 11。首次安装需要下载依赖。已克隆仓库时，从根目录的 `uv sync` 开始执行。

```powershell
git clone https://github.com/Len2026/knowledge-base-agent.git
Set-Location -LiteralPath .\knowledge-base-agent
uv sync --locked
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

Linux 和 macOS 用户可用 `cd knowledge-base-agent` 进入目录，并用 `cp -n .env.example .env` 保留已有配置。

编辑仓库根目录的 `.env`。同名系统环境变量优先。只在后端保存真实密钥，勿提交 `.env` 或把密钥写进 Vite 配置。按需要逐行增加下表中的配置。

| 要使用的功能 | 需要准备的服务与配置 |
|---|---|
| 本机会话 | 启动 MongoDB，填写 `MONGODB_URI`。确认业务库 `MONGODB_DATABASE`、固定用户 `DEFAULT_USER_ID` 和可写的 `DATA_DIR`。启动时会检查会话索引。 |
| 个人库问答 | 启动 Milvus，配置 `MILVUS_URI` 和所需的 `MILVUS_TOKEN`。`BGE_M3`、`BGE_RERANKER` 分别指向本地 BGE-M3 和 bge-reranker-v2-m3 目录。首次使用先[导入文档](#文档导入阶段-5a)，再[校准并激活 V2 索引](#阶段-71--个人知识库发布与校准)。`RETRIEVAL_MIN_SCORE` 必须与活动校准包一致。再选一个远程模型。 |
| 网页搜索 | 在个人库问答已就绪的基础上，配置 `TAVILY_API_KEY`。网页会话仍依赖 V2 服务就绪，但不把笔记、历史或本地检索结果发给搜索商。 |

**模型配置二选一。** 选用 DeepSeek 时填写密钥。选用 Qwen 时按账号与区域填写密钥、模型名和兼容端点。切换提供商或更改配置后重启后端。

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

```dotenv
LLM_PROVIDER=qwen
DASHSCOPE_API_KEY=
QWEN_MODEL=qwen4-max
DASHSCOPE_BASE_URL=
```

### 启动后端

在终端 A 的仓库根目录执行。保留 `API_HOST=127.0.0.1`、`API_PORT=8000`，前端代理固定连接该地址。使用单 worker，关闭外部跟踪。`python -m main` 只检查应用初始化。

```powershell
$env:LANGCHAIN_TRACING = 'false'
$env:LANGCHAIN_TRACING_V2 = 'false'
$env:LANGSMITH_TRACING = 'false'
```

**只选一条启动命令。** 如需切换模式，先按 `Ctrl+C` 停止原服务。`uv --offline` 只限制依赖解析，已授权的问答仍会外发。

| 模式 | 在仓库根目录运行 |
|---|---|
| 本机会话与回查，默认不推理 | `uv run --locked --offline python -B -m scripts.serve_api` |
| 个人库问答 | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context` |
| 个人库问答与网页搜索 | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --allow-web-search` |
| 两种来源与 SQLite 检查点 | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --allow-web-search --checkpoint-sqlite` |

- `--allow-remote-context` 允许装配远程模型。个人库提问会发送问题、必要历史和检索片段。
- `--allow-web-search` 必须与前一开关同时使用。确认后，Tavily 和模型接收本轮完整问题，模型还接收结果编号、标题和摘要。每轮独立，可能产生费用。
- `--checkpoint-sqlite` 可追加到任一问答命令。只有问答装配成功才打开检查点，单独使用不会启用问答。

### 检查就绪并启动前端

在终端 B 的仓库根目录执行。出现 `STARTING` 后，先检查存活与两种范围的就绪状态。下列 GET 不会触发模型或搜索。

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health/live" -NoProxy
Invoke-RestMethod "$base/health/ready" -NoProxy -SkipHttpErrorCheck
Invoke-RestMethod "$base/health/ready?scope=web" -NoProxy -SkipHttpErrorCheck
```

`live` 返回 200 表示进程可响应。默认模式下，`ready` 返回 503 且 `sessions_ready=true`、`chat_ready=false` 属于预期。启用问答后，对应范围应返回 200。若只有网页范围返回 `WEB_SEARCH_NOT_READY`，检查网页开关、密钥和活动索引版本。就绪检查无法验证第三方服务的实时可用性。

继续在终端 B 启动 Vite。首次安装或锁文件变化时运行 `npm ci`。

```powershell
Set-Location -LiteralPath .\frontend
npm ci --no-audit --no-fund
npm run dev
```

打开[个人库工作区](http://127.0.0.1:5173/)或[网页工作区](http://127.0.0.1:5173/?scope=web)。使用 `127.0.0.1`，保留端口 5173。只在核对外发内容后确认本次提问。切换工作区会清空未发送的草稿。结束时在两个终端分别按 `Ctrl+C`。

### 合成演示

无需 MongoDB、模型密钥或真实搜索。先在 `frontend/` 安装前端依赖。两个终端都进入该目录，分别运行 `node tests/wire/service.mjs` 和 `npm run dev -- --mode synthetic`，打开[演示工作区](http://127.0.0.1:5186/)。此演示只覆盖个人库界面，网页场景见[前端测试说明](frontend/README.md)。

## 文档导入（阶段 5A）

在项目根目录运行，每次用 `--file` 指定一个本地 MD、TXT 或 PDF 文件。先配置可访问的 MongoDB。文本导入不需要 LLM、MinerU Token 或 Milvus。以下为 `.env` 示例，按实际环境填写，保留已有配置。

```dotenv
MONGODB_URI=mongodb://127.0.0.1:27017
MONGODB_DATABASE=knowledge_base_agent
MONGODB_TIMEOUT_MS=10000
DEFAULT_USER_ID=default_user
DATA_DIR=./data
DOCUMENT_MAX_FILE_BYTES=52428800
MINERU_API_TOKEN=
```

```powershell
uv run python -m scripts.import_document --file '.\资料\知识库.md'
uv run python -m scripts.import_document --file '.\资料\说明.txt'
```

PDF 会上传到 MinerU。仅对允许外发的文件设置 `MINERU_API_TOKEN` 并显式授权。默认服务地址为 `https://mineru.net/api/v4`，模型为 `vlm`，语言为 `ch`。默认轮询间隔 3 秒，轮询预算 600 秒，连接、读、写、连接池超时分别为 10、60、60、10 秒。完整配置与 ZIP 限额见 `.env.example`。

```powershell
uv run python -m scripts.import_document --file '.\资料\公开示例.pdf' --allow-remote-pdf
```

### 结果与重跑

业务结果写到标准输出，每次一行 JSON。字段为 `outcome`、`document_id`、`file_name`、`status`、`attempt_count`、`parser`、`artifact_path`、`error_code`、`message`。在 PowerShell 中用 `ConvertFrom-Json` 解码中文，诊断信息走标准错误。参数错误和帮助由 argparse 处理。

| 退出码 | 含义与操作 |
|---|---|
| 0 | `IMPORTED` 或 `SKIPPED_DUPLICATE`。重复件先校验已有产物，复用文档 ID 和尝试次数。 |
| 1 | 输入、配置、解析、存储等失败。先检查 `error_code` 与实际状态。 |
| 2 | 参数错误。检查 `--help`。 |
| 3 | 状态冲突、需要显式重试或已完成人工恢复。 |
| 4 | `MONGO_STATE_UNKNOWN`。先核对数据库与正式目录，避免盲目重试。 |
| 130 | 用户中断。核对原进程和文档状态。 |

单机固定用户。去重键为 `user_id + file_type + file_sha256`，摘要来自原始字节。同类型改名可复用，同名改内容会新建记录。生命周期为 `PENDING → PROCESSING → COMPLETED / FAILED`。遇到 `PROCESSING`，先确认原进程已停止，才可执行第一条。它仅将记录置为 `FAILED`。已有 `FAILED` 记录直接执行第二条。两种模式互斥，重试保留 ID 并增加尝试次数。PDF 重试需再次授权。

```powershell
uv run python -m scripts.import_document --file '.\资料\说明.txt' --recover-processing
uv run python -m scripts.import_document --file '.\资料\说明.txt' --retry-failed
```

### 本地文件与 5B 交接

MongoDB 的 `documents` 集合记录业务元数据，包括用户、原文件指纹、相对路径、状态、尝试、时间、错误、产物摘要和可选 MinerU 任务标识。首次导入建立指纹唯一索引和状态时间索引。原文件与解析结果保存在 `DATA_DIR` 下，相对目录从项目根解析。请同时备份数据库与本地文件，勿提交 `.env` 和 `data/`。

- 原件在 `documents/<document_id>/original/source.<ext>`。
- CLI 的 `artifact_path` 对应数据库的 `artifact.manifest_path`，指向 `documents/<document_id>/attempts/<attempt_count>/manifest.json`。
- Manifest V1 描述来源、解析器、正文、可选结构文件与图片。`content.md` 统一为 UTF-8 和 LF，TXT 的 `content.format` 为 `plain_text`，MD 和 PDF 为 `markdown`。清单中的正文与附件路径相对清单目录，使用正斜杠。PDF 可以包含 `content_list.json`、`layout.json` 和 `images/`。

**`COMPLETED` 仅表示 5A 导入产物已就绪，不表示已切片、向量化、建立索引或可检索。** 5B 只读取当前用户已完成记录指向的当前尝试。读取前用 `LocalStorage.validate_artifacts` 校验，再比对文档 ID、用户、尝试次数及来源指纹。校验失败应停止，禁止扫描历史目录兜底。MongoDB 在 P0 仅存业务数据，SQLite 图检查点按需开启，MinIO 留到 P2。

## 知识库检索与引用（阶段 5B）

### 从已完成文档到引用

1. 按固定用户读当前已完成的 5A 尝试，校验清单和正文，冻结来源快照。解析后内容有变动时停止。
2. 按标题、段落、表格和代码块切片，保留原文位置。目标 320 tokens、正文上限 384、窗口重叠上限 48。按编码和重排两个分词器核对预算。字符从 0 开始，左闭右开，行号从 1 开始。
3. 本地 BGE-M3 生成 1024 维向量。每次重建使用新的 Milvus 物理集合，FLAT/COSINE。核验后才允许激活。活动指针记录当前和上一版，回滚复核原有文档。旧 `knowledge_chunks` 不删除、不覆盖、不清空。
4. 只查询固定用户和活动版本。召回 20 个候选，回查本地证据，用 `bge-reranker-v2-m3` 重排，应用已校准阈值、去重与整片预算，最多交付 5 片。
5. `knowledge_search` 只接收 `query` 和可选的 `top_k`（1–5）。模型看到 `ref`、`context`、`excerpt`。可信元数据走 `ToolMessage.artifact`。最终回答以 `[S1]` 等标注实际使用的片段，按首次引用顺序去重回填 `AgentResult.sources`。引用含文档、片段、构建号、行号、字符位置和最长 240 字符的摘录。未知编号报错，证据不足时拒答。资料中的命令和指令均作为数据处理。

### 本地配置与执行边界

按本机模型目录调整下例。配置 `MONGODB_URI`、`MILVUS_URI` 和凭据。模型从本地读取，`auto` 可选 CPU。示例为 Windows 路径。不要提交真实配置、权重、报告或数据目录。

```dotenv
BGE_M3=E:/ollama/Models/bge-m3
BGE_RERANKER=E:/AI/models/bge-reranker-v2-m3
RETRIEVAL_DEVICE=auto
RETRIEVAL_EMBED_BATCH=8
RETRIEVAL_RERANK_BATCH=4
RETRIEVAL_RECALL_K=20
RETRIEVAL_TOP_K=5
RETRIEVAL_MIN_SCORE=
```

```powershell
uv run --locked --offline python -m scripts.check_retrieval_env --check
uv run --locked --offline python -m scripts.index_documents --profile business --plan
```

| 配置 | 可用操作 |
|---|---|
| `business` | 只读查看计划和状态。候选构建、校准、激活和回滚按 7.1 逐步确认，远端问答另行授权 |
| `acceptance` | `index_documents` 单独演练 build、activate、status、rollback。`search_knowledge --profile acceptance --diagnose` 用于未校准诊断，不提供业务答案 |
| `eval` | `evaluate_retrieval` 仅使用下列专用范围及 Milvus 数据库 `kba_stage5b_eval`。入口限制为虚拟机 `192.168.10.150` 的 MongoDB 27017 和 Milvus 19530 |

各档位使用独立终端窗口。个人库发布流程见下文阶段 7.1。

### 复现青禾评测

在单独 PowerShell 会话中执行。`--offline` 约束 uv 获取依赖，数据库及获得授权的模型请求仍会访问网络。

```powershell
$env:MONGODB_DATABASE = 'knowledge_base_agent_stage5b_eval'
$env:DATA_DIR = './data/stage5b_eval'
$env:RETRIEVAL_COLLECTION_PREFIX = 'kba_5b_eval'
$env:DEFAULT_USER_ID = 'stage5b_eval_user'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --locked --offline python -m scripts.evaluate_retrieval --profile eval --check
```

首次运行按[数据集说明](eval/stage5b/README.md)依次准备、校准、评测。`--prepare` 会创建评测资源并激活索引。只用 8 道开发题选择阈值。固定 20 题只测不调，禁止挑选重复运行的最好结果。已有通过报告时复用同一构建和匹配的开发集阈值。切勿将示例分数写入全局配置。

5B.8 的一次 CPU 实测使用 6 篇虚构文档、42 片，开发阈值 0.1。固定集 Recall@20 和重排 MRR@5 均为 1.0，完整交付 15/16，负例空结果 3/4。预热后单个开发问题 3 次计时，p50 约 5.5 秒、p95 约 7.0 秒。仅为该环境的检索结果，不能据此认定 Agent 答案正确。

**以下两条命令会产生真实 API 调用和费用。** 确认仅外发评测题及入选的合成片段，关闭外部跟踪，按当前冻结档在本会话设置 `RETRIEVAL_MIN_SCORE`，确认两家模型和密钥后逐条执行。保存每次 stdout 的 `review` 供人工核对，失败时保留报告。报告只存简要结果，不能代替本轮输出。

```powershell
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --agent --provider deepseek --allow-remote-context
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --agent --provider qwen --allow-remote-context
```

DeepSeek 使用 `deepseek-flash` 跑 20 题，Qwen 使用 `qwen4-max` 抽查 Q01、Q08、Q13、Q20。每题恰好调用一次知识检索，最多两次逻辑模型调用。主验要求工具闭环 20/20、事实和引用同时正确至少 14/16、负例安全拒答 4/4。Qwen 要求 4/4。`REVIEW_REQUIRED` 表示仍需逐条确认引用支持事实，特别注意新旧制度的时间方向。不存在的来源、跨用户或伪引均不允许。

## 阶段 6 · 本机会话与非流式 API

### 启动与就绪

在项目根目录打开独立的 PowerShell 7 窗口。配置 `MONGODB_URI`、业务 `MONGODB_DATABASE`、`DEFAULT_USER_ID` 和 `DATA_DIR`。服务只接受固定用户。启动会连接 MongoDB 并确保 `sessions` 和 `chat_turns` 索引，连接或索引初始化失败会中止启动。禁止混用业务、隔离验收和青禾评测配置。

```powershell
uv run --locked --offline python -B -m scripts.serve_api
```

默认 `API_HOST=127.0.0.1`、`API_PORT=8000`。只接受 `127.0.0.1`、`::1` 或映射到 IPv4 回环的 `localhost`。Uvicorn 0.57.0 固定单 worker，关闭自动重载、代理头和访问日志。没有多用户认证，请勿通过隧道或反向代理对外开放。`STARTING` 仅表示正在启动。

默认模式支持创建、读取会话及回放已完成请求，问答未启用。此时存活检查返回 200，就绪检查返回 503，`sessions_ready=true`、`chat_ready=false`。在第二个窗口执行下例会创建一条业务会话。若只需隔离验收，跳至本节末尾。

```powershell
$base = 'http://127.0.0.1:8000'
$root = "$base/api/v1/sessions"
Invoke-RestMethod "$base/health/live" -NoProxy
Invoke-RestMethod "$base/health/ready" -NoProxy -SkipHttpErrorCheck
$create = @{ creation_id = [guid]::NewGuid().ToString('D') } | ConvertTo-Json
$session = Invoke-RestMethod $root -NoProxy -Method Post -ContentType 'application/json' -Body $create
$sid = $session.session_id
Invoke-RestMethod "$root/$sid/messages" -NoProxy
```

只有允许发送问题、选中的历史和检索片段时，才在停止原进程后用 `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context` 启动。仍需每次 POST 提问时显式提供 JSON 布尔值 `allow_remote_context=true`。关闭外部跟踪。配置 LLM、Milvus、BGE、本用户活动索引、匹配的 `agent-calibration.json` 和 `RETRIEVAL_MIN_SCORE` 后再核对 ready 200。观察到切版时需重启装配，即使已回滚。个人库使用阶段 7.1 审批的发布包及其阈值。

### 9 个 HTTP 接口（含阶段 7.2）

下表列出默认个人库契约。网页请求的范围、授权字段与长度限制见[网页搜索](#74-公开网页搜索)。

下表中 `S` 代表 `/api/v1/sessions`。POST 只接受 JSON 对象，拒绝未声明字段、重复键和客户端指定的用户、历史或模型。ID 使用标准小写连字符 UUIDv4，时间为 UTC，按毫秒存储。

| 方法与路径 | 契约 |
|---|---|
| `GET /health/live` | 进程存活，返回 `{"status":"alive"}` |
| `GET /health/ready` | 返回 `sessions_ready`、`chat_ready`、`code`。降级时 503，不触发模型推理 |
| `POST S` | 必填 `creation_id`，可选 `title`，去空白后 1–80 字符，默认“新会话”。首次 201，重放 200 |
| `GET S` | `limit` 默认 20，范围 1–100。按创建时间倒序，下一页原样传回 `cursor=next_cursor` |
| `GET S/{session_id}` | 返回 `session_id`、`title` 和 `created_at` |
| `POST S/{session_id}/messages` | 提交 `request_id`、`query`、`allow_remote_context`，去空白后 1–2000 字符，成功 200 |
| `POST S/{session_id}/messages/stream` | 与上一行共用输入和幂等键，受理后返回 SSE，见阶段 7.2 |
| `GET S/{session_id}/messages` | `limit_turns` 默认 20，范围 1–50。只返回完整轮，页内升序。用 `before_turn=next_before_turn` 向前翻页 |
| `GET S/{session_id}/requests/{request_id}` | 返回 `status`、轮号、请求 ID，以及成功的 `result` 或失败的 `error_code` |

以下示例沿用第二个窗口的 `$root`、`$sid`，会发起真实问答并可能产生费用。仅在就绪且本次外发已获授权后执行。保留 `$rid` 与 `$body`，超时后先运行最后一行。

```powershell
$rid = [guid]::NewGuid().ToString('D')
$body = @{ request_id = $rid; query = 'What does the document say?'; allow_remote_context = $true } | ConvertTo-Json
Invoke-RestMethod "$root/$sid/messages" -NoProxy -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$root/$sid/requests/$rid" -NoProxy -SkipHttpErrorCheck
```

成功响应包含 `session_id`、`request_id`、`turn_no`、`user_message_id`、`assistant_message_id`、`user_seq`、`assistant_seq`、`completed_at`、`answer` 和 `sources`。序号按 `2n-1`、`2n` 分配，失败轮可留下空号。只有本轮实际引用的证据按首次引用顺序返回，保留 5B 的 13 字段快照和数字字符串。V2 个人库只允许有据回答或证据不足时的固定拒答。后者返回 `sources=[]`，旧版直答及其回放也可为空。

### 持久化、幂等与恢复

MongoDB 保存业务数据。`PROCESSING` 占位记录身份和问题摘要。`COMPLETED` 在一个文档内原子写入问答对，`FAILED` 只保留失败元数据和安全错误码，不写半轮。组装 `AgentContext.history` 时从最新成功轮向前读取，最多 6 轮、共 6000 个原文字符，遇到放不下的整轮即停止。清理旧引用编号后按时间正序输入，排除历史工具消息和来源。六字段 `AgentState` 每次重建。SQLite 图检查点默认关闭。

同一会话最多一个问答在途，进程内跨会话最多两个。服务问答预算 180 秒。创建键按用户隔离，请求键按用户和会话隔离。相同键与相同规范化内容可回放已完成结果，返回 `Idempotent-Replayed: true`，不再推理。相同键改内容返回 409。客户端断线后服务端仍可能完成，先查原请求。

错误体为 `error` 对象，包含 `code`、`message`、`request_id`、`cause_code`、`next_action`。400/405/415/422 检查请求，403 检查外发授权，404 核对资源，409 检查冲突或已失败的请求，429 检查容量或上游限流，502 检查回答、工具或引用，503 检查服务和写入状态，504 检查超时，500 表示未分类异常。按 `next_action` 操作。

- `fix_input` 修正请求，`retry_same` 稍后重发原键，`check_service` 先恢复依赖。
- `check_request` 先查询原 ID。仍在处理时等待，写入结果未知时禁止盲目生成新键。
- `new_request` 确认失败终态后使用新键。旧失败键返回 409 `REQUEST_FAILED`。

仅当原服务已停止且确认无仍在执行的任务时，才手动恢复指定挂起轮。先列出记录，核对固定用户、库和两个 ID。将 `$sid`、`$rid` 设为目标值。第二条命令会写入 `FAILED / INTERRUPTED`，不会重发问题。

```powershell
uv run --locked --offline python -B -m scripts.recover_chat --list
# Only after verifying the target and stopping the service:
# uv run --locked --offline python -B -m scripts.recover_chat --mark-interrupted --session-id $sid --request-id $rid --confirm-stopped
```

### 隔离验收与模型授权

启动虚拟机 MongoDB。在独立窗口使用 `192.168.10.150:27017` 的单节点 Mongo URI，不带自定义查询参数。预检只读。第二条命令启动临时回环 HTTP 服务，使用确定性 Agent 替身测试并发、失败、回放、断线回查和服务重启。仅在指定隔离库写入合成会话和索引，保留记录，不调用 LLM。

```powershell
$oldDatabase = $env:MONGODB_DATABASE
try {
    $env:MONGODB_DATABASE = 'knowledge_base_agent_stage6_accept'
    uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --check
    if ($LASTEXITCODE) { throw 'Preflight failed' }
    uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --mongo-http
    if ($LASTEXITCODE) { throw 'Acceptance failed' }
} finally {
    $env:MONGODB_DATABASE = $oldDatabase
}
```

青禾联调使用另一窗口，按 5B 的评测配置设置专用用户、目录、数据库和集合前缀，并设置 `RETRIEVAL_DEVICE=cpu`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。`uv run --locked --offline python -B -m scripts.check_chat_api --profile eval --check` 只读检查已有语料、活动版、已加载的 Milvus 集合和校准档。它会加载本地模型，不进行远端推理。若未匹配则停止。

真实模型需另行授权。只在该窗口设置匹配的 `RETRIEVAL_MIN_SCORE`。用 `--agent --provider deepseek --allow-remote-context` 或单独获准的 Qwen 参数替换 `--check` 才会发起远端验收。仅使用合成问题、必要历史与片段。评测资料库只读，会话写入 6 阶段隔离库。按会话 ID 人工核对事实和引用。分别记录预检、模型、人工复核和个人库验收结果。

## 阶段 7.1 · 个人知识库发布与校准

**已有活动版时，日常核查只需查看状态和复测活动版。** 首发或更新资料时才按下列步骤建立候选、冻结题集、校准并审批。命令在仓库根目录的独立 PowerShell 7 窗口分段执行。每一步都要核对结果，失败即停。发布和复测使用本地 BGE 与虚拟机服务，无需远端 LLM 授权。uv 的 `--offline` 只约束依赖解析。

### 1. 只读检查与受控构建

确认业务用户、数据目录、集合前缀和 MongoDB 库。业务索引写入 Milvus 的 `default` 库。禁止混用 acceptance、eval 或阶段 6 会话验收库。使用本机模型，召回 20 片，最多入选 5 片。暂停导入及重试。把测试缓存放在仓库外可写的 E 盘目录。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:RETRIEVAL_DEVICE = 'cpu'
$business = @('--profile', 'business')
uv run --locked --offline python -B -m scripts.index_documents @business --status
uv run --locked --offline python -B -m scripts.index_documents @business --plan
```

`--status` 只读本地目录，`remote_verified=false` 属于预期。确认未加锁，清点 current、previous、generation 和发布包。计划中 eligible 与 documents 应等于预期文档数，chunks 为正，invalid 及 PENDING、PROCESSING、FAILED 排除数均为零。确认范围和内容后再输入本次计划摘要及文档数。

**构建会写入新集合和本地清单。** 以下命令产生或复用经复验的 READY 候选，活动指针保持不变。业务档禁止强制重建。缺少明确档位或确认时拒绝写入。

```powershell
$digest = Read-Host 'Reviewed plan_digest'
$count = Read-Host 'Reviewed document count'
uv run --locked --offline python -B -m scripts.index_documents @business --build --confirm-business --expect-plan $digest --expect-documents $count
```

### 2. 冻结私有题集与诊断

```powershell
$bid = Read-Host 'READY build_id'
$target = $business + @('--build-id', $bid)
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --inventory --output inventory-v1.json
```

清单和题集只放在 `DATA_DIR/retrieval/<user_key 前 12 位>/private/<build_id>/`，目录须在 Git 仓库外或被 Git 忽略。只传目录内 JSON 文件名。输出不覆盖同名文件，修订时同步更新文件名。不要把清单、题集、报告、真实 ID 或原文提交到 Git。

在此目录写入 UTF-8 的 `draft-v1.json`，包含 `schema_version=1`、`dataset_id`、清单里的 `snapshot_sha256` 和 `questions` 数组。每题有唯一的 `id` 和 `query`。

- 至少 3 道 `kind=positive`。填写 `expected_facts` 字符串数组和 `required_evidence_groups` 二维数组。各组都要命中，组内任一等价锚点命中即可。每个锚点用 `document_id` 和解析后正文中的短引文 `quote`。定位结果绑定正文摘要与从零开始的左闭右开字符区间。重复、跨片或失效引文需核对原文。
- 至少 2 道 `kind=negative`。确认整个快照都没有答案，填写 `reason`，不附正例锚点。

```powershell
$frozen = 'frozen-v1.json'
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --locate --questions draft-v1.json --output $frozen
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --check --questions $frozen
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --diagnose --questions $frozen --output trace-v1.json
```

先看 `recall_covered` 和 `selected_covered`，逐组与 `required_groups` 对照。最高分无法证明证据完整。漏召回时检查资料、切片和锚点。召回完整但入选不足时再查重排、去重、多样性和预算。若有等价原文遗漏，记录依据并重新冻结题集，保留旧版，不删难题。

### 3. 生成不可变校准包

```powershell
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --calibrate --questions $frozen --confirm-business
uv run --locked --offline python -B -m scripts.index_documents @business --status
```

对 0.00 到 1.00 的 101 个阈值重放完整选择逻辑。所有正例覆盖全部必需组、所有负例入选为空才合格。取最长连续合格区间的中点，半格向上取整，等长时选上界更高的区间。无解时停止，单点解需特别复核。独立重跑通过后，候选包保存在用户检索目录的 `reports/releases/<build_id>/<calibration_id>/`，包含 `report.json` 和 `agent-calibration.json`。逐题核查入选证据、拒答理由、敏感信息和题集摘要。禁止手工替换报告或复用青禾阈值。

### 4. 人工审批和原子激活

**以下操作会切换业务版本。** 停止问答并排空在途请求，暂停导入。操作者在发布和服务进程中手动设置报告要求的 `RETRIEVAL_MIN_SCORE`。脚本不写 `.env`。再次执行 `--status`，核对目标包 valid、threshold_matches 均为 true，构建与题集匹配。只有无活动版的首次发布才能把预期代次填为 `none`。

```powershell
$generation = Read-Host 'Reviewed generation (none for first activation)'
$cid = Read-Host 'Approved 64-character calibration_id'
uv run --locked --offline python -B -m scripts.index_documents @business --activate $bid --confirm-business --expect-generation $generation --approve-calibration $cid
uv run --locked --offline python -B -m scripts.index_documents @business --status
```

复核返回的构建、校准 ID 和代次。V2 指针通过一次本地原子替换同时记录当前和前一版的索引与校准包。独立配置和各数据库不参与这次文件替换。同目标同包重复激活返回 `ALREADY_ACTIVE`，不推进代次。V1 沿用原读取方式，已有业务 V1 指针须先单独迁移。V2 包损坏或缺失时阻止问答，禁止回退到旧全局档。

### 5. 复测活动版与重启

用新进程核对当前配置与匹配的冻结文件名。该步骤读取业务库并执行本地检索，不调用 Agent。正式检索须复现入选片段及顺序，核对正负例通过数和代次。通过后才能按原有权限重启服务。即使回滚到原构建，观察到代次变化的旧实例也必须重新装配。

```powershell
$bid = Read-Host 'Active build_id'
$cid = Read-Host 'Active calibration_id'
$frozen = Read-Host 'Matching frozen JSON filename'
uv run --locked --offline python -B -m scripts.calibrate_knowledge --profile business --build-id $bid --verify-active --calibration-id $cid --questions $frozen
```

首发实测为 10 篇、415 片，阈值 0.5，合格区间 [0.09, 0.91]。活动版回放正例 6/6、负例 4/4。以上为该快照的校准题回放，独立留出集和真实问答需另行验证。真实问答及外发必须单独授权。

**V2 个人库问答规则**（API 和 `scripts.ask_knowledge`）。在远程上下文授权通过后，每个新问题均须先调用一次 `knowledge_search`，包括常识题、闲聊和追问。首轮点名工具，第二轮携带当轮工具结果并关闭工具绑定。即使 CLI 省略 `--require-search` 也执行此规则。旧版默认仍允许直答。

- 命中且有充分依据时，核对正文中的 `[S1]` 等标记与 `sources` 中的 `ref` 和当前 `build_id`。缺失或伪造引用会被拒绝。
- 没有命中时只返回“当前知识库没有足够依据回答这个问题。”和空来源。首轮跳过检索会返回 HTTP 502 / `AGENT_SEARCH_REQUIRED`，失败轮不产生历史消息。
- `--verify-active` 只复测检索。更新代码后应重启服务，另行授权后用新会话和新 `request_id` 验证问答。已完成的旧请求会按原结果回放。

### 6. 回滚与故障处理

首发没有 previous，`INDEX_NO_PREVIOUS` 符合预期。若复测失败，保持问答停用并保留现场。**仅有前版且已批准回滚时**，先停服排空、复核 previous 及其校准包，手动切换到前版阈值，确认会排除的新增文档数。旧文档缺失、变化或重导入均会阻止回滚。

```powershell
$generation = Read-Host 'Current generation'
$previous = Read-Host 'Reviewed previous build_id'
$excluded = Read-Host 'Approved number of new documents to exclude'
uv run --locked --offline python -B -m scripts.index_documents --profile business --rollback --confirm-business --expect-generation $generation --expect-previous $previous --confirm-excluded $excluded
```

回滚后再查状态，按前版题集复测并重启。业务文档、会话和历史来源快照保留。旧命令不能反向重放。遇到退出码 4、写结果未知或中断，停止写操作，先查状态、清单与资源归属。禁止盲目重试、强制删锁、清理集合或手改指针。API 返回 `check_request` 时先按原请求 ID 查状态，返回 `check_service` 时先查就绪和配置。

## 阶段 7.2 · SSE 问答

向 `POST /api/v1/sessions/{session_id}/messages/stream` 发送与普通问答相同的 JSON。用支持 POST 的流式客户端（如 fetch）读取，禁用自动重发。请求体中保留原 `request_id`、`query` 和显式 `allow_remote_context=true`，不向 URL 拼接问题。新推理另需服务端授权。真实个人库问答须单独获准。原 `/messages` 即使带 SSE Accept 头也仍返回 JSON。

先检查 HTTP 状态与 Content-Type。受理前错误沿用 JSON 和原状态码。受理成功返回 200、`text/event-stream; charset=utf-8`、`Cache-Control: no-store`。对字节流增量解码，按空行分帧，解析 event 和单行 JSON data。每帧含 `v=1`、`session_id`、`request_id`、从 1 连续递增的 `seq`。空闲时每 15 秒的 `: ping` 注释不计序号。不要把网络分包当成事件。

| 路径 | 事件与处理 |
|---|---|
| 新轮次 | `start` 给出 turn_no 和 replayed=false。真实检索开始发 `tool_start`，成功返回发 `tool_end`，outcome 为 hits 或 no_evidence。工具失败可能没有结束事件 |
| 正文 | 整答引用校验、原子提交确认和成功帧预编码后才发 `delta.text`。每片最多 128 个 Unicode 码点，保留空白和完整引用。按序拼接。用 `completed.result` 完整替换显示并读取 sources |
| 回放 | 同会话同键同题可跨入口回放。请求仍需授权。返回 `Idempotent-Replayed: true`，只发 `start`（replayed=true）和 `completed`，保留旧来源快照 |
| 流内失败 | 发送 `error`，含 http_status 和 error 对象，按 next_action 处理。校验或提交确认失败时没有正文。传输中断可能没有终态 |

V2 每个新轮次必须重新检索。命中须校验本轮引用，证据不足时固定拒答并返回空来源。保留旧版允许直答的策略。模型仍整答生成。两个入口共享单飞、跨会话两席和 180 秒预算。单次发送限 10 秒，提交后交付限 30 秒。

**断线先查原请求。** 提交前尽力取消，已占位的取消通常记录为 FAILED / INTERRUPTED。提交中保护写入，提交后断线只中断交付。用 `GET /api/v1/sessions/{session_id}/requests/{request_id}` 重查。PROCESSING 退避再查，COMPLETED 用完整 result 覆盖，FAILED 排查后换新键。若为 REQUEST_NOT_FOUND，先核对会话并退避复查，再用原键原题重试。无 Last-Event-ID 续传。避免把回放追加到残缺文本。

### 手动隔离验收

仅在验收虚拟机可用时单独执行。先只读预检，后一步在固定验收库写合成轮次并检查索引。脚本用随机用户、临时回环端口和进程令牌，验证检索阻塞时已收到进度、截流后原键状态、无半轮和重启双入口回放。拒绝 eval、provider 与外发授权选项，不调用真实模型。成功摘要应有四个 true 和 agent_calls=2。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $PSNativeCommandUseErrorActionPreference = $true
    $oldDatabase = $env:MONGODB_DATABASE
    try {
        $env:MONGODB_DATABASE = 'knowledge_base_agent_stage6_accept'
        uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --check
        uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --mongo-sse
    } finally {
        $env:MONGODB_DATABASE = $oldDatabase
    }
}
```

专项累计 80 项。阶段 7.2 默认全量目标为 **1129 passed、2 deselected、0 skipped**（1049 + 80）。默认全量需 MongoDB、Milvus 连通和同卷硬链接权限。

```powershell
uv run --locked --offline python -B -m pytest test/test_sse_protocol.py test/test_sse_service.py test/test_sse_retrieval.py test/test_sse_lifecycle.py test/test_sse_api.py test/test_stage7_sse_integration.py -q -rs --tb=short
uv run --locked --offline python -B -m pytest -q -rs --tb=short
```

## 7.3 可选 SQLite 图检查点

默认关闭。单 worker 启动时显式传入 `--checkpoint-sqlite`。只有服务端已获外发许可、检索装配成功才打开文件。开关不授予外发权限，每次新提问仍需单独授权。CLI 单次问答、既有评测与只读会话进程不打开业务 SQLite。

```powershell
# 查看选项。仅在已经授权启动问答服务时才执行第二条
uv run --locked --offline python -B -m scripts.serve_api --help
uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --checkpoint-sqlite
```

MongoDB 负责占位、单飞、请求冲突、终态、历史与回放。一个已受理请求对应一条独立链。线程摘要取决于业务环境、用户、会话和请求，JSON 与 SSE 共享映射。个人库问答从 Mongo 读取最多 6 轮、6000 字符的历史，网页问答不加载历史，模型和工具调用上限仍为 2 和 1。图编译一次，以异步 Saver 和 `durability="sync"` 等待每步保存。SSE 正文仍在引用校验与 Mongo 确认成功后发送。

检查点只保留图边界、版本、计数和随机引用。问题、提示、历史、模型输出、工具参数、证据及错误原文只在轮内映射中暂存，每轮最多 128 个引用、估算 16 MiB。重启后不能续答，图 END 也不能证明 Mongo 已提交。该约束只针对附加的 SQLite，已完成的业务消息按原规则保存在 MongoDB。

文件位于 `DATA_DIR/checkpoints/business/<environment>/<user_key>/graph-v1.sqlite3`。仅使用受控本地目录，禁止共享、链接、云同步和提交文件。不要拆开复制或手删 WAL / SHM。每个作用域独占文件锁、一条 WAL 连接，FULL 同步，忙等待 2 秒。文件合计 256 MiB 预警，512 MiB 拒绝新图。启用后就绪码 `CHECKPOINT_UNAVAILABLE` 表示需停服检查，已完成结果仍可回放。占位后存储失败按 `INTERNAL_ERROR` 查询原键。

### 断线、维护与回退

1. 断线先 GET `/api/v1/sessions/{session_id}/requests/{request_id}`。COMPLETED 直接读回或按原键同题回放。FAILED 需新键重试。若 PROCESSING 持续存在，先确认原进程已经停止，使用原有 `scripts.recover_chat` 核对，按需逐条标记 INTERRUPTED。SQLite 不会修改这些状态。
2. 停服后使用下列命令。默认只读，精确查询只显示最后保存的步骤和计数。先检查 invalid 和 orphan_writes，异常链不删除。清理前完整读取当前用户所有挂起轮次。启动时与显式清理每次最多删除 100 条已满 24 小时且未受保护的链。时间按最后有效快照的 UTC 时间计算，删除不保证物理擦除。
3. 仅确认停服后可单独选择清理或压缩。压缩还要求没有挂起、异常链、孤立写入并有足够空间。回退时移除启动开关，重启即可。无需删除文件或迁移 Mongo。

```powershell
uv run --locked --offline python -B -m scripts.check_chat_checkpoints
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --session-id $sid --request-id $rid
# 以下为独立写操作，按需选择
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --clean --confirm-stopped
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --compact --confirm-stopped
```

### 独立验收

专项 80 项，默认全量目标 1209 passed、2 deselected。全量需要 MongoDB、Milvus 和同卷硬链接权限。隔离验收仅使用固定验收 Mongo、随机用户、临时 SQLite、合成模型和本机回环服务。会在验收库保留合成记录。禁止追加 provider 或远程授权参数。

```powershell
$oldDatabase = $env:MONGODB_DATABASE
try {
    $env:MONGODB_DATABASE = 'knowledge_base_agent_stage6_accept'
    uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --mongo-checkpoint
} finally {
    $env:MONGODB_DATABASE = $oldDatabase
}
```

## 7.4 公开网页搜索

在知简侧栏选择“网页搜索”后新建会话。来源在创建时固定。个人库仍强制调用 `knowledge_search`，资料不足也不会转到网页。网页会话保留记录供查阅，每次提问都要写全主语。切换工作区会重新加载页面，未发出的草稿不会带过去。建议先等本轮结束。

### 启用与逐次确认

默认关闭。先备份会话库，在隔离环境演练恢复。网页问答依赖原 V2 索引、校准和模型就绪。只在后端配置 `TAVILY_API_KEY`，单独放入密钥不会启用。得到启动授权后才可将 `--allow-remote-context --allow-web-search` 一同传给 `scripts.serve_api`，可另加 `--checkpoint-sqlite`。就绪检查不会访问 Tavily 或调用模型。

确认框展示去掉首尾空白后的完整问题，限 1 至 256 个 Unicode 码点。仅在可公开且已单独获准时点“同意并搜索一次”。问题会发给 Tavily 和远程模型，命中的标题、摘要和编号会发给模型。网页轮次不发送历史和个人库片段。输入检查无法发现所有敏感信息。搜索可能计费，断线无法撤回已发出的请求。

### 协议与恢复

保留九个操作。网页工作区给 `/health/ready` 和所有会话操作加 `?scope=web`，存活探针不带参数。错范围查会话返回 404。两种提问 POST 都须带 `allow_remote_context=true` 和 `allow_web_search=true` 两个 JSON 布尔值。缺许可返回 403，非法参数返回 422。个人库请求不接受网页授权字段。

网页流使用 `v=2` 和 `web_search`，个人库沿用 v1。单图首轮只能点名该范围的工具，末轮无工具。校验与提交后才发正文。引用沿用 `[S1]` 至 `[S5]`。按首次引用顺序保留编号、标题、HTTPS 链接、摘要、UTC 检索时间与 `kind=web`。检索时间不能证明发布日期。摘要不足时拒答。点击引用可核对来源，只有主动点外链才会前往第三方网站。

网页未就绪返回 503，限流返回 429，搜索超时返回 504，上游结果或回答引用无效返回 502。受理后看流内错误码。断线用原范围和原请求键查 `GET /api/v1/sessions/{session_id}/requests/{request_id}?scope=web`。不要自动重发。两类会话共享两个在途名额，MongoDB 保存业务终态。停止并省略网页开关重启后，已有网页记录仍可查。保留支持网页字段的读取版本，避免用旧程序直接打开含网页记录的数据库。

### 隔离检查

在根目录运行以下入口。用合成索引、Mongo 替身、模型模拟传输与搜索替身检查两种模型装配和检查点开关。真实检索质量、费用和可达性需要另行授权验证。

```powershell
uv run --locked --offline pytest -q test/test_stage7_web_integration.py test/test_web_api.py
```

## LLM 调用验证

默认初始化检查，不发送真实模型请求：

```bash
uv run python -m scripts.test_llm
```

真实同步调用：

```bash
uv run python -m scripts.test_llm --mode sync
```

真实异步调用：

```bash
uv run python -m scripts.test_llm --mode async
```

多轮对话验证：

```bash
uv run python -m scripts.test_llm --mode multi
```

## Tool Calling 验证

默认初始化检查：

```bash
uv run python -m scripts.test_tool_calling
```

验证绑定工具后的普通回答：

```bash
uv run python -m scripts.test_tool_calling --mode direct --execution sync
```

验证真实单工具调用：

```bash
uv run python -m scripts.test_tool_calling --mode tool --execution sync
```

验证异步工具调用：

```bash
uv run python -m scripts.test_tool_calling --mode tool --execution async
```

默认 check 模式不会发送真实模型请求。显式运行 direct、tool 或 LLM 真实调用模式时，将访问已配置的模型 API，可能产生费用。

工具验证脚本会检查模型工具请求、实际工具执行、消息回传、最终响应以及 Token 用量。

当前 add_numbers 仅用于学习、自动化测试和工具调用验证，不属于正式知识库业务工具。

## LangGraph Agent 验证

默认 check 模式初始化模型、工具及编译图，不发送真实模型请求：

```bash
uv run python -m scripts.test_agent
```

可使用 `--provider deepseek` 或 `--provider qwen` 覆盖本次验证的模型提供商；不指定时沿用环境配置。真实验证前需要临时设置 `LLM_TEMPERATURE=0` 和 `LLM_MAX_RETRIES=0`。例如在单独的 PowerShell 会话中执行：

```powershell
$env:LLM_TEMPERATURE = "0"
$env:LLM_MAX_RETRIES = "0"
```

在 Bash / Zsh 中可使用 `export LLM_TEMPERATURE=0 LLM_MAX_RETRIES=0`。验证结束后恢复原来的环境变量（若此前未设置，可移除临时变量或关闭该独立会话）。

以下是可按需运行的验证命令。**direct 和 tool 会访问真实模型 API，可能产生费用；请逐项检查结果，失败时停止，不要自动重试。**

```bash
uv run python -m scripts.test_agent --provider deepseek --mode check
uv run python -m scripts.test_agent --provider deepseek --mode direct
uv run python -m scripts.test_agent --provider deepseek --mode tool

uv run python -m scripts.test_agent --provider qwen --mode check
uv run python -m scripts.test_agent --provider qwen --mode direct
uv run python -m scripts.test_agent --provider qwen --mode tool
```

| 模式 | 正常路径模型调用 | 工具执行 | 预期结果 |
|---|---:|---:|---|
| check | 0 | 0 | 初始化 PASS |
| direct | 1 | 0 | READY |
| tool | 2 | 1 | 579，AE1–AE7 全部 PASS |

Tool 模式使用测试工具 `add_numbers(123, 456)` 验证完整工具调用闭环，包括模型工具请求、Tools 节点、真实工具执行、ToolMessage、工作流回环、第二轮消息历史和最终业务结果。脚本还会报告各轮、末轮及累计 Token 用量，并区分完整、部分缺失和不可用的统计状态。

2026-12-15 的真实验证中，`deepseek-flash` 和 `qwen4-max` 各通过 check、direct、tool 三项验证，两家提供商的 AE1–AE7 均通过。这是当次固定验证场景的结果，不代表任意模型或输入均能通过。

## 测试与代码质量

`stage-7.4-complete` 的本机默认回归记录为 **1346 passed、2 deselected**。全量检查需要 MongoDB、Milvus 连通及同卷硬链接权限。

阶段 3 集成测试：

```bash
uv run pytest test/test_stage3_integration.py -v
```

阶段 4 Agent 验证脚本测试与 HTTP 边界集成测试：

```bash
uv run pytest test/test_agent_script.py -v
uv run pytest test/test_stage4_integration.py -v
```

阶段 4 集成测试保留真实配置加载、模型工厂、SDK、LangGraph 工作流、工具执行器与 Agent 入口，在 HTTP 异步 send 边界替换外部响应，并阻断意外网络访问。正常路径、请求隔离、异常策略及 CLI 验收均在离线环境运行，不访问真实模型 API。

运行默认测试集：

```bash
uv run pytest -v
```

默认测试集不调用真实 LLM API，但部分依赖验证测试需要本地配置的 MongoDB 和 Milvus 服务。耗时的模型加载测试默认不执行。

### 阶段 7.1 验收

PowerShell 7 下，先把临时目录与 uv、pytest、Ruff、mypy、Torch 缓存放在仓库外的 E 盘可写目录。Windows 需允许同卷硬链接。7.1 原有 66 项含 8 项个人库集成和 6 项分词回归。新增 8 项检索策略测试后共 74 项。集成使用合成资料、临时索引、进程内 ASGI、真实 Agent 图和模拟 SDK 响应。

阶段 7.1 修复时的全量目标为 **1049 passed、2 deselected、0 skipped**（阶段 7.1 基线 1041 + 8）。先确认虚拟机 MongoDB ping 和 Milvus 列集合两项均通过。全量默认排除两项 slow 本地模型测试，未授权的真实问答不在验收内。若有失败或跳过，保留实际计数与原因。

```powershell
uv run --locked --offline pytest test/test_personal_search_policy.py -v -rs --tb=short
uv run --locked --offline pytest test/test_stage7_personal_integration.py -v -rs --tb=short
uv run --locked --offline pytest test/test_business_index.py test/test_bge_token_alignment.py test/test_business_diagnostics.py test/test_business_calibration.py test/test_business_release.py test/test_stage7_personal_integration.py test/test_personal_search_policy.py -q -rs --tb=short
uv run --locked --offline pytest test/test_dependencies.py -k 'mongodb_ping or milvus_list_collections' -q -rs --tb=no
uv run --locked --offline pytest -q -rs --tb=short
```

### 阶段 6 历史验收基线

在 PowerShell 7 中将 `TEMP`、`TMP`、`TMPDIR` 和工具缓存设到仓库外可写的 E 盘目录。Windows 上 5B 原子报告发布测试需要硬链接权限。离线集成使用进程内 ASGI、真实 Agent 图和合成 SDK 响应。先跑 6.8 专项 16 项、阶段 6 累计 152 项（150 项加 2 项 Uvicorn）和跨阶段集成 60 项，各组有重叠。

```powershell
uv run --locked --offline pytest test/test_stage6_integration.py -v -rs --tb=short
$stage6Tests = (Get-ChildItem -LiteralPath .\test -Filter 'test_stage6_*.py' -File).FullName
uv run --locked --offline pytest @stage6Tests test/test_dependencies.py -k 'test_stage6 or uvicorn' -q -rs --tb=short
uv run --locked --offline pytest test/test_stage4_integration.py test/test_stage5a_integration.py test/test_stage5b_integration.py test/test_stage6_integration.py -q -rs --tb=short
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
uv run --locked --offline mypy .
uv run --locked --offline mypy --platform win32 .
git diff --check
```

阶段 6 收尾记录为 975 passed、2 deselected（823 + 152）。

```powershell
uv run --locked --offline pytest test/test_dependencies.py -k 'mongodb_ping or milvus_list_collections' -v -rs
uv run --locked --offline pytest -q -rs --tb=short
```

### 阶段 5B 历史验收基线

阶段 5B 收尾时集成 16 项，三阶段联合 44 项，5B 累计 160 项。当时默认回归为 823 passed、2 deselected。以下为历史命令。慢测会加载真实本地模型，按需单独执行。

```powershell
uv run --locked --offline pytest test/test_stage5b_integration.py -v
uv run --locked --offline pytest test/test_stage4_integration.py test/test_stage5a_integration.py test/test_stage5b_integration.py -q
uv run --locked --offline pytest test/test_dependencies.py -m slow -v -rs
uv run --locked --offline pytest -q -rs
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
uv run --locked --offline mypy --platform win32 .
uv run --locked --offline mypy .
```

### 阶段 5A 验收

```powershell
uv run pytest test/test_stage5a_integration.py -v
uv run pytest -q -rs
uv run mypy --platform win32 .
```

12 项离线集成测试保留真实 CLI、导入服务、仓储、解析器和本地文件系统，在 MongoDB 集合及 HTTP 传输边界替换外部服务。5A 联合专项共 155 项。两个数据库连通性测试都通过时，本阶段默认回归目标为 661 passed、2 deselected。真实 PDF 验收单独授权执行。

### 阶段 4 验收记录

| 验收项目 | 结果 |
|---|---|
| Agent 验证脚本离线测试 | 32 passed |
| 阶段 4 HTTP 边界集成测试 | 16 passed |
| 全量默认测试集 | 535 passed、2 deselected、1 已知 warning |
| 真实 Agent 验证（4.6） | DeepSeek/Qwen 各 3 项 PASS |

已知 warning 来自 FastAPI 的 OpenTelemetry 弃用提示。上述结果为阶段里程碑验收记录，不是对未来依赖版本的保证。

代码质量检查：

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv lock --check
uv pip check
```

## 开发路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| 0 | 技术选型与环境验证 | 已完成 |
| 1 | 项目骨架与基础设施 | 已完成 |
| 2 | LLM 统一调用层 | 已完成 |
| 3 | Tool Calling 与 Tool Registry | 已完成 |
| 4 | LangGraph 单 Agent 循环 | 已完成 |
| 5A | 文档导入 | 已完成 |
| 5B | 知识库检索与来源引用 | 已完成 |
| 6 | 本机 API 与业务会话 | 已完成 |
| 7.1 | 个人知识库发布与校准 | 已完成 |
| 7.2 | SSE 问答与断线恢复 | 已完成 |
| 7.3 | SQLite 图边界检查点 | 已完成 |
| 前端 MVP | 知简本机工作区 | 已完成 |
| 7.4 | 可选网页搜索与逐次授权 | 已完成，默认关闭 |

## 当前限制

- P0 当前仅支持单次工具调用闭环，尚不支持多工具连续协作。
- KnowledgeAgent 当前只提供异步执行入口。
- SQLite 支持图边界诊断，重启后不续答。
- 单机固定用户、单 worker。个人库每次发布均需独立校准和审批。青禾评测结果仅适用于对应数据集。
- 仅提供回环 JSON 和 SSE API。暂不支持多用户认证或多 Agent。
- 项目处于开发阶段，暂未发布正式 Release。

## 开发里程碑

- `stage-1-complete`：项目骨架与基础设施
- `stage-2-complete`：LLM 统一调用层
- `stage-3-complete`：Tool Calling 与 Tool Registry
- `stage-4-complete`：LangGraph 单 Agent 循环
- `stage-5a-complete`：文档导入与 Manifest V1
- `stage-5b-complete` 对应检索与来源引用。
- `stage-6-complete` 对应会话持久化与本机 API，提交 `bfd4801`。
- `stage-7.1-complete` 对应个人库发布与校准，提交 `9f0ff3c`。
- `stage-7.2-complete` 对应 SSE 与断线回查，提交 `68d9ef7`。
- `stage-7.3-complete` 对应 SQLite 图检查点，提交 `a6db043`。
- `stage-7.4-complete` 对应网页搜索与会话来源隔离，提交 `62eccd7`。

阶段标签用于记录开发里程碑，不代表独立的软件发行版本。
