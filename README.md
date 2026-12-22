# Knowledge Base Agent

[English](README.en.md) | 简体中文

一个以个人知识库为核心的 AI Agent 项目，采用 Python、LangChain 和 LangGraph 技术体系，逐步实现大模型对话、工具调用、知识库检索与会话管理能力。

> 当前版本：0.1.0  
> 已实现阶段 5B 的隔离检索与 Agent 引用。P0 API 和会话管理仍在开发中。

## 项目简介

Knowledge Base Agent 面向个人知识管理与智能问答场景，目标是构建一个能够理解用户问题、主动调用工具、检索知识文档并提供来源引用的 AI Agent。

项目采用分阶段开发方式，从基础设施和统一 LLM 调用层开始，逐步实现工具调用、Agent 工作流、知识库检索及 API 服务。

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
| API 框架 | FastAPI（待实现业务接口） |
| 业务数据库 | MongoDB（文档元数据与导入状态） |
| 向量数据库 | Milvus 2.5.5，PyMilvus 3.0.4 |
| 自动化测试 | pytest |
| 代码质量 | Ruff、mypy |

## 项目结构

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Agent 接口、状态、节点、路由、编译图与统一入口
│   ├── config/         # 应用配置管理
│   ├── bootstrap/      # 检索 Agent 装配
│   ├── core/           # 异常与日志等基础设施
│   ├── documents/      # 文档模型、仓储、解析器、本地存储与导入服务
│   ├── integrations/   # MinerU, BGE, Milvus
│   ├── llm/            # LLM 模型工厂与统一调用层
│   ├── retrieval/      # 切片、索引、查询和评测
│   └── tools/          # 工具注册、执行与调用闭环
├── eval/stage5b/       # Qinghe corpus, development and fixed questions
├── scripts/            # Import, index, search, evaluation and verification CLIs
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

`KnowledgeAgent(client, executor)` 构建并复用真实的 LangGraph 编译图，通过 `await agent.run(context)` 接收 `AgentContext` 并返回 `AgentResult`。每次运行独立构建初始状态；当前不使用 Checkpointer，不保留跨请求的对话历史。

| 运行约束 | 当前值 |
|---|---:|
| `MAX_LLM_CALLS` | 2 |
| `MAX_TOOL_CALLS` | 1 |
| `GRAPH_RECURSION_LIMIT` | 8 |

直接回答只调用一次模型。正常工具路径调用两次模型、执行一次工具。检索模式下只有经核验且在最终回答中实际引用的证据会进入 `AgentResult.sources`。普通回答和无证据拒答返回空列表，非法引用或重复工具调用会失败。

## 快速开始

### 1. 环境要求

- Python 3.11
- uv
- Git

### 2. 获取项目

```bash
git clone https://github.com/Len2026/knowledge-base-agent.git
cd knowledge-base-agent
```

### 3. 安装依赖

```bash
uv sync --locked
```

### 4. 配置环境变量

Windows PowerShell：

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Linux / macOS：

```bash
cp -n .env.example .env
```

根据实际模型服务填写 API Key、模型名称与 Base URL。

DeepSeek：

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

Qwen：

```dotenv
DASHSCOPE_API_KEY=
QWEN_MODEL=qwen4-max
DASHSCOPE_BASE_URL=
```

完成两套模型配置后，只需修改 `LLM_PROVIDER` 即可切换提供商。

请勿将包含真实 API Key 的 `.env` 文件提交到版本控制系统。

### 5. 应用初始化

```bash
uv run python main.py
```

当前入口用于应用配置与基础设施初始化，尚未启动正式 API 服务。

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

**`COMPLETED` 仅表示 5A 导入产物已就绪，不表示已切片、向量化、建立索引或可检索。** 5B 只读取当前用户已完成记录指向的当前尝试。读取前用 `LocalStorage.validate_artifacts` 校验，再比对文档 ID、用户、尝试次数及来源指纹。校验失败应停止，禁止扫描历史目录兜底。MongoDB 在 P0 仅存业务数据，SQLite Checkpointer 计划在 P1 接入，MinIO 留到 P2。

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
| `business` | `index_documents` 只开放只读 `--plan`。`ask_knowledge` 要求业务活动版、独立的 `agent-calibration.json` 和明确外发许可。评测报告不能直接用作该文件 |
| `acceptance` | `index_documents` 单独演练 build、activate、status、rollback。`search_knowledge --profile acceptance --diagnose` 用于未校准诊断，不提供业务答案 |
| `eval` | `evaluate_retrieval` 仅使用下列专用范围及 Milvus 数据库 `kba_stage5b_eval`。入口限制为虚拟机 `192.168.10.150` 的 MongoDB 27017 和 Milvus 19530 |

个人资料进入正式检索前应独立校验至少 3 道正例和 2 道负例。当前业务 CLI 未提供校准档发布和索引写入流程。不要混用上述配置或手工替换活动指针。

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

### 阶段 5B 验收

集成 16 项，三个阶段联合 44 项，5B 专项累计 160 项。默认回归目标为 823 passed、2 deselected、0 skipped，包含 5B.4 追加的两项 tokenizers 依赖测试。先将两个数据库连接和本地模型路径导入测试进程环境。两项 slow 模型测试单跑，MongoDB 和 Milvus 连通测试均须通过。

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
| 5B | 知识库检索与来源引用 | 已实现，按验收门槛归档 |
| 6 | API 与基础会话 | 待开发 |

## 当前限制

- P0 当前仅支持单次工具调用闭环，尚不支持多工具连续协作。
- KnowledgeAgent 当前只提供异步执行入口。
- 尚未实现 Checkpointer 与跨请求持久化记忆。
- 单机固定用户。业务库的写入和校准档发布尚未通过 CLI 开放。评测语料的成绩不能外推到个人库。
- 尚未提供正式 FastAPI 对话接口和持久化会话管理。
- 项目处于开发阶段，暂未发布正式 Release。

## 开发里程碑

- `stage-1-complete`：项目骨架与基础设施
- `stage-2-complete`：LLM 统一调用层
- `stage-3-complete`：Tool Calling 与 Tool Registry
- `stage-4-complete`：LangGraph 单 Agent 循环
- `stage-5a-complete`：文档导入与 Manifest V1
- `stage-5b-complete` 仅在检索、真实 Agent、人工引用复核和全量回归通过后创建。

阶段标签用于记录开发里程碑，不代表独立的软件发行版本。
