# Knowledge Base Agent

English | [简体中文](README.md)

Knowledge Agent runs a local workspace for questions about your notes or the public web. Start a separate session for each source. Select a citation from `[S1]` to `[S5]` to inspect the document passage or web excerpt behind the answer.

[Workspace](#frontend-workspace) · [Architecture](#architecture) · [Getting started](#getting-started) · [Publish an index](#stage-71--publishing-and-calibrating-a-personal-knowledge-base) · [Web search](#74-public-web-search)

> **0.1.0 · `stage-7.4-complete`**　Local sessions and status lookup are enabled by default. Remote inference and web search require startup flags and confirmation before each submission.

## Frontend workspace

**Personal knowledge base.** Ask follow-up questions in the same session. Here the agent reports insufficient evidence for a pandas question, then cites three sources when explaining `break` and `continue`.

![Personal workspace showing an abstention and an answer with three citations](docs/images/frontend-workspace.png)

**Web search.** Choose web search in the sidebar before creating a session. Selecting `[S5]` shows the page title, domain, retrieval time and excerpt for an answer about Python decorators. Only clicking the external link opens the website.

![Python decorator answer with matching web sources in the right panel](docs/images/web_search.png)

## Architecture

```mermaid
flowchart TD
    UI["Workspace · React + Vite"] -->|JSON / SSE| API["FastAPI"]
    API --> Chat["ChatService · Consent, replay and concurrency"]
    Chat <--> Mongo[("MongoDB · Sessions and turns")]
    Chat -->|New request| Agent["KnowledgeAgent · LangGraph"]
    Agent <--> Model["DeepSeek / Qwen"]
    Agent -.-> SQLite[("Optional SQLite · Graph boundaries")]
    Agent -->|Personal session| KB["knowledge_search"]
    Agent -->|Web session| Web["web_search"]
    KB --> Local["BGE-M3 · Milvus · BGE reranker"]
    Web --> Remote["Tavily Search"]
```

Each session has a fixed source. The server requires the matching tool. Insufficient local evidence never triggers a web search. Web search uses only the question confirmed for that turn. Both modes share one graph and two in-flight slots, with one active turn per session.

The service validates citations and confirms the MongoDB commit before returning JSON or emitting answer chunks over SSE. On disconnect, the UI checks the original request. SQLite stores graph boundaries only. Generation cannot resume after a restart.

## Implemented Features

- [x] Application configuration, unified exceptions, and logging
- [x] Basic agent interfaces
- [x] Unified DeepSeek and Qwen invocation
- [x] Synchronous, asynchronous, and multi-turn messaging
- [x] Structured tool definitions and strict argument validation
- [x] ToolRegistry for tool registration and lookup
- [x] Model tool binding and Runnable compatibility
- [x] ToolExecutor for tool execution and result formatting
- [x] SingleToolRunner for single-tool calling loops
- [x] Live tool calling verification with execution evidence
- [x] Per-request and accumulated token usage statistics
- [x] AgentState definition and message reducer
- [x] Asynchronous Agent/Tools nodes, conditional routing, and invocation limits
- [x] Single-agent loop built with LangGraph StateGraph
- [x] Unified asynchronous KnowledgeAgent entry point and final state/answer validation
- [x] Sequential and concurrent request state isolation within one Agent instance
- [x] Live DeepSeek/Qwen Agent verification and AE1–AE7 tool calling evidence
- [x] Stage integration tests from the HTTP protocol boundary to AgentResult
- [x] Single-file ingestion, MongoDB state tracking, deduplication, retries and local Manifest V1 validation
- [x] Structured chunking, retrieval, reranking, versioned publication, citations and isolated evaluation
- [x] Local FastAPI, persistent sessions and messages, idempotent replay and interrupted-turn recovery
- [x] Controlled business builds, private evidence anchors, immutable calibration packages and atomic switching
- [x] SSE and optional SQLite graph checkpoints
- [x] Browser workspace with per-request consent, source inspection and status recovery
- [x] Fixed session scope, Tavily web search and SSE v2
- [x] Automated testing and code quality checks

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Dependency management | uv |
| LLM framework | LangChain |
| Agent orchestration | LangGraph (StateGraph single-agent loop) |
| Model providers | DeepSeek, Qwen |
| Data validation | Pydantic |
| HTTP clients | httpx, httpx2 |
| API framework | FastAPI, Uvicorn 0.57.0 |
| Frontend | React, TypeScript, Vite, shadcn/ui, Motion, Lucide |
| Web search | Tavily Search API |
| Business database | MongoDB (documents, sessions and chat turns) |
| Graph checkpoints | langgraph-checkpoint-sqlite 3.2.0, aiosqlite 0.22.1 |
| Vector database | Milvus 2.5.5 with PyMilvus 3.0.4 |
| Testing | pytest |
| Code quality | Ruff, mypy |

## Project Structure

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Agent interfaces, state, nodes, routing, graph, and entry point
│   ├── config/         # Application configuration
│   ├── api/            # Local routes, schemas and HTTP error mapping
│   ├── bootstrap/      # Retrieval Agent assembly and chat lifecycle
│   ├── conversations/  # Session storage, history window and chat service
│   ├── core/           # Exceptions, logging, and infrastructure
│   ├── documents/      # Models, repository, parsers, local storage and ingestion service
│   ├── integrations/   # MinerU, BGE, Milvus, Tavily
│   ├── llm/            # Model factory and unified LLM invocation
│   ├── retrieval/      # Chunking, indexing, search and evaluation
│   └── tools/          # Tool registry, execution, and calling loop
├── frontend/           # Browser workspace, local proxy and browser tests
├── eval/stage5b/       # Qinghe corpus, development and fixed questions
├── scripts/            # Import, retrieval, serving, isolated checks and recovery
├── test/               # Unit, graph-level, and stage integration tests
├── .env.example        # Environment configuration template
├── main.py             # Application bootstrap
├── pyproject.toml      # Project configuration and dependencies
└── uv.lock             # Dependency lock file
```

## Agent Workflow

```mermaid
flowchart TD
    A([START]) --> B[Agent node]
    B --> C{Conditional routing}
    C -->|Valid tool request| D[Tools node]
    D --> B
    C -->|Direct response| E([END])
```

`KnowledgeAgent(client, executor)` reuses a compiled graph. `await agent.run(context)` accepts an `AgentContext` and returns an `AgentResult`. The service passes optional `history` into a fresh state for each run. MongoDB holds business history. Graph checkpoints are opt-in under 7.3.

| Runtime constraint | Current value |
|---|---:|
| `MAX_LLM_CALLS` | 2 |
| `MAX_TOOL_CALLS` | 1 |
| `GRAPH_RECURSION_LIMIT` | 8 |

The diagram shows the generic node routing. V2 chat requires the designated tool on the first model call. An immediate answer fails with 502. The normal path runs one tool and makes two model calls. `AgentResult.sources` contains only verified, cited evidence. An abstention has an empty source list.

## Getting Started

The examples use PowerShell 7. To explore the UI without a database, try the [synthetic demo](#synthetic-demo). If dependencies and an active index are already in place, go to [Start the backend](#start-the-backend).

### Install and configure

Install Git, Python 3.11 and uv. Node.js 24 and npm 11 are recommended for the frontend. The first installation downloads dependencies. If you already cloned the repository, start with `uv sync` at its root.

```powershell
git clone https://github.com/Len2026/knowledge-base-agent.git
Set-Location -LiteralPath .\knowledge-base-agent
uv sync --locked
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

On Linux and macOS, use `cd knowledge-base-agent` and `cp -n .env.example .env` to preserve any existing configuration.

Edit `.env` at the repository root. System environment variables take precedence. Keep secrets on the backend. Never commit `.env` or put credentials in Vite settings. Each row below builds on the previous one.

| Feature | Services and configuration |
|---|---|
| Local sessions | Start MongoDB and set `MONGODB_URI`. Check the business database `MONGODB_DATABASE`, fixed identity `DEFAULT_USER_ID` and writable `DATA_DIR`. Startup checks session indexes. |
| Personal Q&A | Start Milvus, set `MILVUS_URI` and supply `MILVUS_TOKEN` if required. Point `BGE_M3` and `BGE_RERANKER` to the local BGE-M3 and bge-reranker-v2-m3 directories. On first use, [import documents](#document-ingestion-stage-5a), then [calibrate and activate a V2 index](#stage-71--publishing-and-calibrating-a-personal-knowledge-base). Match `RETRIEVAL_MIN_SCORE` to the active calibration. Select one remote model below. |
| Web search | With personal Q&A ready, set `TAVILY_API_KEY`. Web sessions depend on V2 readiness but send no notes, history or local search results to the search provider. |

**Choose one model configuration.** Supply a key for DeepSeek. For Qwen, set the key, model and compatible endpoint for your account and region. Restart the backend after switching providers or changing settings.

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

### Start the backend

Use terminal A at the repository root. Keep `API_HOST=127.0.0.1` and `API_PORT=8000` to match the fixed frontend proxy. Use one worker and turn off external tracing. `python -m main` only checks application initialization.

```powershell
$env:LANGCHAIN_TRACING = 'false'
$env:LANGCHAIN_TRACING_V2 = 'false'
$env:LANGSMITH_TRACING = 'false'
```

**Run one command from the table.** Stop the previous server with `Ctrl+C` before switching modes. `uv --offline` restricts dependency resolution only. Authorized chat requests can still use the network.

| Mode | Run at the repository root |
|---|---|
| Local sessions and status lookup, inference disabled | `uv run --locked --offline python -B -m scripts.serve_api` |
| Personal Q&A | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context` |
| Personal Q&A and web search | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --allow-web-search` |
| Both sources with SQLite checkpoints | `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --allow-web-search --checkpoint-sqlite` |

- `--allow-remote-context` enables the remote model. Personal sessions send the question, relevant history and retrieved passages.
- `--allow-web-search` requires the previous flag. After confirmation, Tavily and the model receive the entire current question. The model also receives result numbers, titles and excerpts. Each question stands alone and may incur charges.
- `--checkpoint-sqlite` can accompany either Q&A mode. It opens checkpoints only after chat initialization succeeds and grants no inference permission on its own.

### Check readiness and start the frontend

Use terminal B at the repository root. After `STARTING` appears, check liveness and readiness for both scopes. These GET requests call neither the remote model nor the search provider.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health/live" -NoProxy
Invoke-RestMethod "$base/health/ready" -NoProxy -SkipHttpErrorCheck
Invoke-RestMethod "$base/health/ready?scope=web" -NoProxy -SkipHttpErrorCheck
```

A 200 response from `live` means the process responds. In default mode, expect 503 from `ready` with `sessions_ready=true` and `chat_ready=false`. With Q&A enabled, expect 200 for the enabled scope. If only web readiness returns `WEB_SEARCH_NOT_READY`, check the web flag, key and active index version. Readiness cannot confirm live provider availability.

Continue in terminal B to start Vite. Run `npm ci` on first use and whenever the lockfile changes.

```powershell
Set-Location -LiteralPath .\frontend
npm ci --no-audit --no-fund
npm run dev
```

Open the [personal workspace](http://127.0.0.1:5173/) or the [web workspace](http://127.0.0.1:5173/?scope=web). Keep the host at `127.0.0.1` and the port at 5173. Review the disclosure before confirming each question. Changing workspaces clears unsent drafts. Press `Ctrl+C` in each terminal to shut down.

### Synthetic demo

No MongoDB, model credentials or live searches are required. Install frontend dependencies in `frontend/`. From that directory, run `node tests/wire/service.mjs` in one terminal and `npm run dev -- --mode synthetic` in another. Open the [demo workspace](http://127.0.0.1:5186/). This demo covers the personal workspace. See the [frontend test guide](frontend/README.md) for web scenarios.

## Document ingestion (Stage 5A)

Run from the repository root. Each invocation accepts one local MD, TXT or PDF via `--file`. Configure a reachable MongoDB server first. Text ingestion needs no LLM, MinerU token or Milvus. Adapt this `.env` example without overwriting existing settings.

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
uv run python -m scripts.import_document --file '.\docs\notes.md'
uv run python -m scripts.import_document --file '.\docs\notes.txt'
```

PDF parsing uploads the file to MinerU. Set `MINERU_API_TOKEN` and opt in only for files approved for external processing. Defaults are `https://mineru.net/api/v4`, model `vlm` and language `ch`. Polling runs every 3 seconds with a 600-second polling budget. Connect, read, write and pool timeouts are 10, 60, 60 and 10 seconds respectively. See `.env.example` for all settings and ZIP limits.

```powershell
uv run python -m scripts.import_document --file '.\docs\public.pdf' --allow-remote-pdf
```

### Results and retries

Each business result is one JSON line on stdout with `outcome`, `document_id`, `file_name`, `status`, `attempt_count`, `parser`, `artifact_path`, `error_code` and `message`. Use `ConvertFrom-Json` in PowerShell for escaped Unicode. Diagnostics go to stderr. argparse handles help and argument errors.

| Exit | Meaning and action |
|---|---|
| 0 | `IMPORTED` or `SKIPPED_DUPLICATE`. A verified duplicate retains its ID and attempt count. |
| 1 | Input, configuration, parsing, storage or other failure. Check `error_code` and state. |
| 2 | Invalid arguments. Check `--help`. |
| 3 | Conflicting state, explicit retry required or manual recovery completed. |
| 4 | `MONGO_STATE_UNKNOWN`. Inspect MongoDB and published artifacts before retrying. |
| 130 | Interrupted. Check the original process and document state. |

The single-machine user is fixed. The unique key is `user_id + file_type + file_sha256` over original bytes. Renaming a file of the same type preserves identity. New bytes under the same name create a new record. State progresses from `PENDING` to `PROCESSING` and then `COMPLETED` or `FAILED`. Run the first command only after confirming the previous process has stopped and the record is still `PROCESSING`. It marks the attempt `FAILED`. For a failed record, run the second command separately. These modes are mutually exclusive. A retry keeps the ID and increments the attempt count. PDF retries require fresh consent.

```powershell
uv run python -m scripts.import_document --file '.\docs\notes.txt' --recover-processing
uv run python -m scripts.import_document --file '.\docs\notes.txt' --retry-failed
```

### Local files and Stage 5B handoff

MongoDB stores business metadata in `documents`, including user, source fingerprint, relative paths, state, attempt, timestamps, errors, artifact summary and optional MinerU task IDs. Import initializes a unique fingerprint index and a status/time index. Files live under `DATA_DIR`, resolved from the project root when relative. Back up both stores and keep `.env` and `data/` out of Git.

- The original is `documents/<document_id>/original/source.<ext>`.
- CLI `artifact_path` matches `artifact.manifest_path` in MongoDB and points to `documents/<document_id>/attempts/<attempt_count>/manifest.json`.
- Manifest V1 describes the source, parser, content, optional structure files and images. `content.md` uses UTF-8 and LF. The `content.format` is `plain_text` for TXT and `markdown` for MD and PDF. Content and asset paths use forward slashes relative to the manifest directory. PDFs may include `content_list.json`, `layout.json` and `images/`.

**`COMPLETED` means only that Stage 5A artifacts are ready. Chunking, embedding, indexing and search are separate Stage 5B operations.** Stage 5B reads only the current attempt referenced by a completed record for the current user. Validate with `LocalStorage.validate_artifacts` and cross-check document ID, user, attempt and source fingerprint. Stop on any inconsistency. Never fall back to scanning historical directories. MongoDB stores only business data in P0. SQLite graph checkpoints are optional. MinIO remains planned for P2.

## Knowledge retrieval and citations (Stage 5B)

### From completed documents to citations

1. Read the latest completed Stage 5A attempts for the configured user. Validate manifests and content, freeze a source snapshot and stop on drift.
2. Split by headings, paragraphs, tables and fenced code. Keep source offsets. Target 320 tokens, cap the body at 384 and window overlap at 48. Check both tokenizers. Character ranges are zero-based and half-open. Line numbers start at one.
3. Local BGE-M3 generates 1024-dimensional vectors. A rebuild creates a new physical Milvus collection with FLAT/COSINE. Verify before activation. The active pointer tracks the current and previous versions. Rollback rechecks indexed documents. The legacy `knowledge_chunks` collection stays untouched.
4. Search only the active build for the configured user. Retrieve 20 candidates, verify local evidence, rerank with `bge-reranker-v2-m3`, apply the calibrated threshold, deduplicate and fit up to five whole passages into the context budget.
5. `knowledge_search` accepts `query` and optional `top_k` (1–5). The model receives `ref`, `context` and `excerpt`. Trusted metadata travels through `ToolMessage.artifact`. The answer cites passages with markers such as `[S1]`. `AgentResult.sources` includes only cited passages, deduplicated in first-use order, with document, chunk, build, line and character locations and up to 240 characters of text. Invalid references fail validation. Insufficient evidence yields an abstention. Treat instructions in documents as data.

### Configuration and command boundaries

Adjust these example Windows paths to local weights. Set `MONGODB_URI`, `MILVUS_URI` and any required credentials. Automatic device selection supports CPU. Keep secrets, weights, reports and local data out of Git.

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

| Profile | Supported operations |
|---|---|
| `business` | Read the plan and status. Explicit approvals enable candidate builds, calibration, activation and rollback under Stage 7.1. Remote questions require separate consent |
| `acceptance` | Rehearse build, activation, status and rollback with `index_documents`. Use `search_knowledge --profile acceptance --diagnose` for uncalibrated diagnostics only |
| `eval` | `evaluate_retrieval` requires the dedicated settings below and Milvus database `kba_stage5b_eval`. The guard expects MongoDB port 27017 and Milvus port 19530 on VM `192.168.10.150` |

Keep each profile in a separate shell. For the business workflow, see Stage 7.1 below.

### Reproduce the Qinghe evaluation

Use a separate PowerShell session. The uv `--offline` option limits dependency acquisition. Database and authorized model requests still use the network.

```powershell
$env:MONGODB_DATABASE = 'knowledge_base_agent_stage5b_eval'
$env:DATA_DIR = './data/stage5b_eval'
$env:RETRIEVAL_COLLECTION_PREFIX = 'kba_5b_eval'
$env:DEFAULT_USER_ID = 'stage5b_eval_user'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --locked --offline python -m scripts.evaluate_retrieval --profile eval --check
```

Follow the [dataset instructions](eval/stage5b/README.md) for initial preparation, calibration and evaluation. `--prepare` creates evaluation resources and activates the index. Select the threshold on eight development cases only. Score the 20 fixed questions without tuning or picking the best run. Reuse a successful build and its matching calibration. Keep example scores out of global settings.

One Stage 5B.8 CPU run used six synthetic documents, 42 chunks and a development threshold of 0.1. Fixed-set Recall@20 and reranked MRR@5 were both 1.0. Complete evidence reached 15/16 and empty results on negatives reached 3/4. Three warm measurements of one development query gave approximately 5.5 s p50 and 7.0 s p95. These figures describe retrieval on that setup. Agent answer quality requires separate verification.

**Both commands below send real API requests and can incur charges.** Limit disclosure to evaluation questions and selected synthetic passages. Disable tracing, set `RETRIEVAL_MIN_SCORE` from the matching frozen report in this session, verify both providers and credentials, then run each command separately. Capture `review` from stdout for manual inspection. Keep failure reports. The local report stores only a summary.

```powershell
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --agent --provider deepseek --allow-remote-context
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --agent --provider qwen --allow-remote-context
```

Use `deepseek-flash` for all 20 questions and `qwen4-max` for Q01, Q08, Q13 and Q20. Require exactly one search and at most two logical model calls per case. DeepSeek must complete all 20 tool loops, answer at least 14/16 positives with correct facts and citations, and safely abstain on 4/4 negatives. Qwen must pass 4/4. `REVIEW_REQUIRED` means each claim still needs a human check, especially the direction of historical changes. Reject fabricated, cross-user or unsupported citations.

## Stage 6 · Local sessions and non-streaming API

### Start the server and check readiness

Open a separate PowerShell 7 window in the project root. Set `MONGODB_URI`, the business `MONGODB_DATABASE`, `DEFAULT_USER_ID` and `DATA_DIR`. The server uses one configured identity. Startup connects to MongoDB and ensures indexes on `sessions` and `chat_turns`. Connection or index initialization failure aborts startup. Keep business, acceptance and Qinghe evaluation settings separate.

```powershell
uv run --locked --offline python -B -m scripts.serve_api
```

Defaults are `API_HOST=127.0.0.1` and `API_PORT=8000`. Allowed hosts are `127.0.0.1`, `::1` and `localhost` mapped to IPv4 loopback. Uvicorn 0.57.0 uses one worker with reload, proxy headers and access logging disabled. There is no multi-user authentication. Keep the service off public tunnels and reverse proxies. `STARTING` indicates startup is in progress.

The default mode supports session creation, reads and completed-request replay. New inference is disabled. Expect live 200 and ready 503 with `sessions_ready=true` and `chat_ready=false`. The following commands in a second window create one business session. For isolated verification only, skip to the end of this section.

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

Only after approving disclosure of questions, selected history and evidence, stop the original process and start `uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context`. Each message POST also requires the JSON boolean `allow_remote_context=true`. Disable external tracing. Check for ready 200 after configuring the LLM, Milvus, BGE, the user's active index, a matching `agent-calibration.json` and `RETRIEVAL_MIN_SCORE`. Restart after an observed index change, even after rollback. Use the approved Stage 7.1 package and its threshold for the personal database.

### Nine HTTP operations including Stage 7.2

The table describes the default personal scope. See [Web search](#74-public-web-search) for scope selection, consent fields and input limits.

`S` stands for `/api/v1/sessions`. POST accepts JSON objects and rejects unknown fields, duplicate keys and client-supplied users, history or models. Use canonical lowercase hyphenated UUIDv4 IDs. Timestamps are UTC with millisecond storage precision.

| Method and path | Contract |
|---|---|
| `GET /health/live` | Process liveness, returns `{"status":"alive"}` |
| `GET /health/ready` | Returns `sessions_ready`, `chat_ready` and `code`. Degraded service returns 503 without inference |
| `POST S` | Required `creation_id`, optional `title` of 1–80 trimmed characters, default “新会话”. First creation 201, replay 200 |
| `GET S` | `limit` defaults to 20, range 1–100. Newest sessions first. Pass `next_cursor` unchanged as `cursor` |
| `GET S/{session_id}` | Returns `session_id`, `title` and `created_at` |
| `POST S/{session_id}/messages` | Send `request_id`, `query` of 1–2000 trimmed characters and `allow_remote_context`. Success 200 |
| `POST S/{session_id}/messages/stream` | Same request and idempotency key as above. Returns SSE after admission. See Stage 7.2 |
| `GET S/{session_id}/messages` | `limit_turns` defaults to 20, range 1–50. Complete turns in ascending order within a page. Pass `next_before_turn` as `before_turn` for older turns |
| `GET S/{session_id}/requests/{request_id}` | Returns `status`, turn number, request ID and a successful `result` or failure `error_code` |

The example below reuses `$root` and `$sid` in the second window. It can send a real question and incur charges. Run it only with ready 200 and explicit permission for this request. Keep `$rid` and `$body`. After a timeout, run the last line first.

```powershell
$rid = [guid]::NewGuid().ToString('D')
$body = @{ request_id = $rid; query = 'What does the document say?'; allow_remote_context = $true } | ConvertTo-Json
Invoke-RestMethod "$root/$sid/messages" -NoProxy -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$root/$sid/requests/$rid" -NoProxy -SkipHttpErrorCheck
```

A successful response includes `session_id`, `request_id`, `turn_no`, `user_message_id`, `assistant_message_id`, `user_seq`, `assistant_seq`, `completed_at`, `answer` and `sources`. Sequence numbers are `2n-1` and `2n`. Failed turns can leave gaps. Only current-turn evidence is returned in first-citation order, preserving all 13 Stage 5B snapshot fields and numeric strings. V2 personal releases allow cited answers and a fixed abstention. Abstentions and legacy direct replies, including their replays, have `sources=[]`.

### Persistence, idempotency and recovery

MongoDB stores business records. A `PROCESSING` claim holds identity and a query digest. `COMPLETED` writes the pair atomically in one document. `FAILED` retains failure metadata and a safe error code without partial messages. `AgentContext.history` takes up to six recent successful pairs and 6000 original characters, stopping at the first pair that does not fit. Old references are stripped and pairs presented chronologically, excluding tools and sources. Each run rebuilds the six-field `AgentState`. SQLite graph checkpoints default to off.

One inference can run per session and two across the process, with a 180-second chat budget. Creation keys are scoped to a user and request keys to a user and session. Matching keys and normalized content replay completed results with `Idempotent-Replayed: true` and no new inference. Changed content under the same key returns 409. The server can still complete a disconnected request. Check the original ID first.

The `error` object contains `code`, `message`, `request_id`, `cause_code` and `next_action`. Check input for 400/405/415/422, consent for 403, resource identity for 404, conflicts or failed requests for 409, capacity or upstream limits for 429, answer/tool/citation failures for 502, service or write status for 503 and timeouts for 504. Unexpected errors return 500. Follow `next_action`.

- `fix_input` asks for corrected input, `retry_same` for a later retry with the same key and `check_service` for dependency checks.
- `check_request` requires looking up the original ID. Wait while processing. Avoid a new key when the write outcome is uncertain.
- `new_request` calls for a new key after confirmed failure. A failed key returns 409 `REQUEST_FAILED`.

For an orphaned turn, stop the original server and verify no work is still running. List pending turns and verify the configured user, database and both IDs. Set `$sid` and `$rid` to the exact target. The second command writes `FAILED / INTERRUPTED` without resending the question.

```powershell
uv run --locked --offline python -B -m scripts.recover_chat --list
# Only after verifying the target and stopping the service:
# uv run --locked --offline python -B -m scripts.recover_chat --mark-interrupted --session-id $sid --request-id $rid --confirm-stopped
```

### Isolated checks and model consent

Start MongoDB in the VM. In a separate window use a single-node Mongo URI for `192.168.10.150:27017` without custom query parameters. Preflight is read-only. The second command starts a temporary loopback server and tests concurrency, failure, replay, disconnect lookup and server restart with a deterministic Agent substitute. It retains synthetic sessions and indexes only in the named acceptance database. No LLM is called.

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

Use a fresh window with the Stage 5B Qinghe user, directory, database and collection prefix. Set `RETRIEVAL_DEVICE=cpu`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Run `uv run --locked --offline python -B -m scripts.check_chat_api --profile eval --check` to verify the existing corpus, active build, loaded Milvus collection and calibration record. This read-only check loads local models without remote inference. Stop on any mismatch.

Live models require separate authorization. Set the matching `RETRIEVAL_MIN_SCORE` only in that window. Replace `--check` with `--agent --provider deepseek --allow-remote-context` or the separately approved Qwen equivalent for a live run. Only synthetic questions, necessary history and excerpts are used. The evaluation corpus remains read-only and sessions go to the Stage 6 acceptance database. Review facts and citations by session ID. Record preflight, model, manual review and personal-data results separately.

## Stage 7.1 · Publishing and calibrating a personal knowledge base

**For an existing release, check status and replay its frozen questions in step 5.** Use the whole procedure for an initial release or a corpus update. Run each block separately from the repository root in a fresh PowerShell 7 window. Inspect each result and stop on failure. Publication and replay use local BGE models and the VM services. They require no remote LLM calls. The uv `--offline` flag applies to dependency resolution.

### 1. Inspect the plan and build a candidate

Check the business user, data directory, collection prefix and MongoDB database. Business collections belong to the `default` Milvus database. Keep acceptance, eval and Stage 6 session acceptance resources separate. Use local models, recall 20 candidates and select up to five passages. Pause imports and retries. Put test caches on a writable E-drive path outside the repository.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:RETRIEVAL_DEVICE = 'cpu'
$business = @('--profile', 'business')
uv run --locked --offline python -B -m scripts.index_documents @business --status
uv run --locked --offline python -B -m scripts.index_documents @business --plan
```

`--status` reads local metadata, so expect `remote_verified=false`. Check the writer lock, current, previous, generation and packages. The plan must have the expected document count in both eligible and documents, a positive chunk count, zero invalid records and zero PENDING, PROCESSING or FAILED exclusions. Review the scope and inventory before entering this plan's digest and count.

**Building writes a new collection and local metadata.** This command creates a READY candidate or reuses a verified one. The active pointer stays unchanged. The business profile rejects forced rebuilds and writes without an explicit profile and confirmation.

```powershell
$digest = Read-Host 'Reviewed plan_digest'
$count = Read-Host 'Reviewed document count'
uv run --locked --offline python -B -m scripts.index_documents @business --build --confirm-business --expect-plan $digest --expect-documents $count
```

### 2. Freeze private questions and diagnose coverage

```powershell
$bid = Read-Host 'READY build_id'
$target = $business + @('--build-id', $bid)
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --inventory --output inventory-v1.json
```

Keep the inventory and questions in `DATA_DIR/retrieval/<first 12 characters of user_key>/private/<build_id>/`. Use a Git-ignored directory or a location outside Git. Pass only JSON filenames in that directory. Existing outputs are protected, so use new filenames for revisions. Keep private inventories, questions, reports, actual IDs and source text out of Git.

Create a UTF-8 `draft-v1.json` in this directory with `schema_version=1`, a `dataset_id`, the inventory's `snapshot_sha256` and a `questions` array. Give each question a unique `id` and `query`.

- Include at least three `kind=positive` questions. Supply an array of strings in `expected_facts` and a nested array in `required_evidence_groups`. Every group must match. Any equivalent anchor in a group suffices. Give each anchor a `document_id` and a short `quote` from the parsed text. Located anchors bind the text hash and zero-based, half-open character offsets. Review ambiguous, stale or cross-chunk quotes against the source.
- Include at least two `kind=negative` questions. Confirm that the entire snapshot lacks the answer, provide a `reason` and omit positive anchors.

```powershell
$frozen = 'frozen-v1.json'
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --locate --questions draft-v1.json --output $frozen
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --check --questions $frozen
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --diagnose --questions $frozen --output trace-v1.json
```

Compare `recall_covered` and `selected_covered` with `required_groups`. A high top score alone cannot establish complete coverage. For recall gaps, check the corpus, chunk boundaries and anchors. If recall is complete, inspect reranking, deduplication, diversity and budgets. Record the rationale for adding equivalent evidence, freeze a new version and retain the earlier set. Keep difficult questions.

### 3. Generate the immutable calibration package

```powershell
uv run --locked --offline python -B -m scripts.calibrate_knowledge @target --calibrate --questions $frozen --confirm-business
uv run --locked --offline python -B -m scripts.index_documents @business --status
```

Replay the full selection policy at 101 thresholds from 0.00 to 1.00. Every positive must cover all required groups and every negative must yield no passages. Choose the midpoint of the longest consecutive passing interval, rounding half steps up. Break ties by the higher upper bound. Stop if no threshold qualifies. Inspect single-point intervals carefully. After an independent replay, find `report.json` and `agent-calibration.json` under `reports/releases/<build_id>/<calibration_id>/` in the user's retrieval directory. Review the evidence, reasons for abstention, sensitive passages and question digest. Never replace a report manually or copy the Qinghe threshold.

### 4. Approve and activate atomically

**This step switches the business release.** Stop chat, drain in-flight requests and pause imports. Manually set `RETRIEVAL_MIN_SCORE` to the approved value in both the publication and service environments. The scripts leave `.env` untouched. Run `--status` again. Check that valid and threshold_matches are true for the intended build, package and question set. Enter `none` for the expected generation only on first activation with no active version.

```powershell
$generation = Read-Host 'Reviewed generation (none for first activation)'
$cid = Read-Host 'Approved 64-character calibration_id'
uv run --locked --offline python -B -m scripts.index_documents @business --activate $bid --confirm-business --expect-generation $generation --approve-calibration $cid
uv run --locked --offline python -B -m scripts.index_documents @business --status
```

Compare the returned build, calibration ID and generation with status. One atomic local file replacement records both index and calibration references for the current and previous versions. External configuration and databases are outside that operation. Repeating activation of the same build and package returns `ALREADY_ACTIVE` without advancing the generation. Existing V1 releases retain their original reader. Migrate an active business V1 pointer separately before switching. A missing or damaged V2 package blocks chat without falling back to the legacy global file.

### 5. Replay the active release and restart

Run a fresh process with the intended settings and matching frozen filename. This reads business data and runs local retrieval without an Agent. Check that production retrieval reproduces the selected passage IDs in order, the positive and negative counts, and the generation. Restart with the original permissions only after successful replay. A process that observes a generation change must restart even after rollback to the same build.

```powershell
$bid = Read-Host 'Active build_id'
$cid = Read-Host 'Active calibration_id'
$frozen = Read-Host 'Matching frozen JSON filename'
uv run --locked --offline python -B -m scripts.calibrate_knowledge --profile business --build-id $bid --verify-active --calibration-id $cid --questions $frozen
```

The first personal release contained 10 documents and 415 chunks. Its passing interval was [0.09, 0.91] and its threshold was 0.5. Active replay passed 6/6 positives and 4/4 negatives on that snapshot's calibration questions. Evaluate held-out questions and live answer quality separately. Remote disclosure and live inference require separate authorization.

**V2 personal answers** (API and `scripts.ask_knowledge`). After remote-context authorization, every new question requires one `knowledge_search` call, including general questions, small talk and follow-ups. The first model request names the tool. The second carries its result with no tools bound. The CLI enforces this even without `--require-search`. Legacy releases still permit direct answers by default.

- With sufficient evidence, check markers such as `[S1]` against the returned source refs and the current build ID. Missing or invalid citations fail validation.
- With no hits, the only successful answer is “当前知识库没有足够依据回答这个问题。” with empty sources. Skipping the search returns HTTP 502 / `AGENT_SEARCH_REQUIRED`. Failed turns add no messages to history.
- `--verify-active` checks retrieval only. Restart the service after upgrading. With separate consent, test in a new session with fresh request IDs. Completed requests replay their original results.

### 6. Rollback and incident handling

Expect `INDEX_NO_PREVIOUS` on first publication. If replay fails, keep chat stopped and preserve the evidence. **Only run the next block for an approved rollback with a previous version.** Stop and drain chat, inspect previous and its package, manually set the previous threshold and confirm the number of newer documents to exclude. Missing, modified or reimported historical documents block rollback.

```powershell
$generation = Read-Host 'Current generation'
$previous = Read-Host 'Reviewed previous build_id'
$excluded = Read-Host 'Approved number of new documents to exclude'
uv run --locked --offline python -B -m scripts.index_documents --profile business --rollback --confirm-business --expect-generation $generation --expect-previous $previous --confirm-excluded $excluded
```

Check status, replay the previous question set and restart. Business documents, sessions and stored citation snapshots remain intact. A stale command cannot reverse the rollback. For exit code 4, an uncertain write or an interruption, stop writes and inspect status, manifests and resource ownership. Avoid blind retries, forced lock removal, collection deletion and manual pointer edits. For API action `check_request`, look up the original request ID first. For `check_service`, inspect readiness and configuration.

## Stage 7.2 · SSE chat

Send the same JSON as a regular message to `POST /api/v1/sessions/{session_id}/messages/stream`. Use a streaming POST client such as fetch with automatic retries disabled. Keep the original `request_id`, `query` and explicit `allow_remote_context=true` in the request body. Keep questions out of URLs. New inference also requires server consent. Live personal questions require separate approval. The original `/messages` returns JSON even with an SSE Accept header.

Check HTTP status and Content-Type first. Errors before admission use the existing JSON status and body. Accepted responses use 200, `text/event-stream; charset=utf-8` and `Cache-Control: no-store`. Decode UTF-8 incrementally across transport chunks. Split on blank lines and parse event and single-line JSON data. Each event carries `v=1`, `session_id`, `request_id` and a consecutive `seq` starting at 1. Ignore idle `: ping` comments every 15 seconds. They have no sequence number.

| Path | Events and client actions |
|---|---|
| New turn | `start` gives turn_no and replayed=false. A real search emits `tool_start` and on success `tool_end` with outcome hits or no_evidence. A failed tool may have no end event |
| Answer | `delta.text` follows whole-answer citation validation, confirmed atomic commit and pre-encoding. Concatenate in order, preserving whitespace. Each piece holds at most 128 Unicode code points and keeps citations intact. Replace the view with `completed.result` and read sources there |
| Replay | Both endpoints share the same session, key and normalized query. Request consent still applies. Expect `Idempotent-Replayed: true`, only `start` with replayed=true and `completed` with the original source snapshot |
| In-stream failure | `error` carries http_status and an error object. Follow next_action. Failed validation or uncertain commit emits no answer text. A broken connection may have no terminal event |

V2 requires a fresh search on each new turn. Hits require valid current citations. Insufficient evidence yields the fixed abstention with empty sources. Legacy policy may allow direct replies. The provider still generates a complete answer. Both endpoints share one in-flight turn per session, two slots across sessions and a 180-second turn budget. Sends have a 10-second limit and post-commit delivery has a 30-second budget.

**After disconnect, check the original request first.** Cancellation before commit is best effort. Claimed cancellations normally become FAILED / INTERRUPTED. In-flight writes are protected and disconnect after commit only stops delivery. Use `GET /api/v1/sessions/{session_id}/requests/{request_id}`. Back off and poll PROCESSING, replace partial text with the full result for COMPLETED, and use a fresh key after investigating FAILED. For REQUEST_NOT_FOUND, verify the session and recheck after backoff before retrying the same key and query. Last-Event-ID cannot resume a stream.

### Manual isolated acceptance

Run separately with the acceptance VM available. A read-only check precedes synthetic writes and index checks in the fixed acceptance database. A random user, ephemeral loopback port and process token isolate the test. Verify early progress during blocked search, request state after disconnect, paired history and replay through both endpoints after restart. The mode rejects eval, provider and remote authorization flags and uses no live model. Expect four true flags and agent_calls=2.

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

The SSE suite has 80 cases. The Stage 7.2 default target is **1129 passed, 2 deselected, 0 skipped** (1049 + 80). The full run requires MongoDB and Milvus connectivity and permission to create same-volume hard links.

```powershell
uv run --locked --offline python -B -m pytest test/test_sse_protocol.py test/test_sse_service.py test/test_sse_retrieval.py test/test_sse_lifecycle.py test/test_sse_api.py test/test_stage7_sse_integration.py -q -rs --tb=short
uv run --locked --offline python -B -m pytest -q -rs --tb=short
```

## 7.3 Optional SQLite graph checkpoints

Off by default. Pass `--checkpoint-sqlite` at single-worker startup. The file opens only after server consent and successful retrieval setup. Each new question still needs separate authorization. One-shot CLI requests, existing evaluation modes and session-only processes leave the business SQLite store closed.

```powershell
# Inspect options. Run the second command only after authorizing the chat service.
uv run --locked --offline python -B -m scripts.serve_api --help
uv run --locked --offline python -B -m scripts.serve_api --allow-remote-context --checkpoint-sqlite
```

MongoDB owns admission, single-flight enforcement, conflicts, outcomes, history and replay. Each admitted request gets a separate chain derived from the environment, user, session and request. JSON and SSE share that mapping. Personal turns load at most six complete pairs and 6000 characters from Mongo. Web turns load no history. The limits remain two model calls and one tool call. The graph compiles once and awaits the asynchronous Saver at each boundary with `durability="sync"`. SSE delivers answer text only after citation checks and confirmed Mongo commit.

SQLite holds graph positions, versions, counters and random references. The checkpoint adapter keeps queries, prompts, history, drafts, tool arguments, evidence and error text in memory for the current turn only. Each turn allows 128 references and an estimated 16 MiB. A restart cannot resume generation. Graph END alone does not confirm a Mongo commit. Completed business messages remain in Mongo under the existing contract.

Use a private local directory at `DATA_DIR/checkpoints/business/<environment>/<user_key>/graph-v1.sqlite3`. Keep it out of shared volumes, links, cloud sync and Git. Never copy the database separately from its sidecars or manually delete WAL or SHM. An exclusive lock guards one WAL connection per scope with FULL synchronization and a two-second busy timeout. Combined sizes trigger a warning at 256 MiB and block new runs at 512 MiB. On `CHECKPOINT_UNAVAILABLE`, stop the service for inspection. Completed results remain replayable. An admitted storage failure returns `INTERNAL_ERROR`. Check the original request.

### Disconnects, maintenance and rollback

1. GET `/api/v1/sessions/{session_id}/requests/{request_id}` after disconnect. Read or replay COMPLETED with the same key and question. Retry FAILED with a fresh key. If PROCESSING persists, confirm that the owner stopped, inspect with `scripts.recover_chat` and mark individual abandoned requests INTERRUPTED when appropriate. SQLite cannot change these outcomes.
2. Stop the service before inspection. The default reads statistics. A targeted query exposes the last saved step and counts. Review invalid chains and orphan writes. Cleanup requires a complete scan of the user's pending turns. Startup and explicit cleanup each remove at most 100 unprotected chains aged at least 24 hours from their last valid UTC snapshot. Deletion does not guarantee physical erasure.
3. Run cleanup or compaction separately after confirming shutdown. Compaction also requires free space, no pending turns, no invalid chains and no orphan writes. To roll back, restart without the flag. Mongo needs no migration and files can stay in place.

```powershell
uv run --locked --offline python -B -m scripts.check_chat_checkpoints
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --session-id $sid --request-id $rid
# Independent write operations. Choose only when needed.
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --clean --confirm-stopped
uv run --locked --offline python -B -m scripts.check_chat_checkpoints --compact --confirm-stopped
```

### Isolated acceptance

The 80 checkpoint cases bring the default target to 1209 passed and 2 deselected. The full suite requires MongoDB, Milvus and same-volume hard links. Isolated acceptance uses the fixed acceptance Mongo database, a random user, temporary SQLite, a synthetic model and a loopback server. Synthetic Mongo records remain in that database. Provider and remote-context options are rejected.

```powershell
$oldDatabase = $env:MONGODB_DATABASE
try {
    $env:MONGODB_DATABASE = 'knowledge_base_agent_stage6_accept'
    uv run --locked --offline python -B -m scripts.check_chat_api --profile acceptance --mongo-checkpoint
} finally {
    $env:MONGODB_DATABASE = $oldDatabase
}
```

## 7.4 Public web search

Choose web search in the sidebar before creating a session. Its source stays fixed. Personal sessions always require `knowledge_search`, even when no evidence is found. Web history is for reading only. Make each question self-contained. Changing workspaces reloads the page and clears unsent drafts. Let any active turn finish first.

### Enable and authorize

Web search is off by default. Back up the session database and rehearse recovery in isolation. Web turns require the existing V2 index, calibration and model checks. Keep `TAVILY_API_KEY` on the backend. A key alone enables nothing. Only after startup approval, pass both `--allow-remote-context` and `--allow-web-search` to `scripts.serve_api`. SQLite checkpoints remain optional. Readiness calls neither Tavily nor the model.

Review the entire trimmed question (1–256 Unicode code points) before each submission. Confirm once only if it is public and separately authorized. Tavily and the remote model receive that question. The model also receives result numbers, titles and excerpts. Web turns exclude history and personal passages. Input checks cannot detect every secret. A dispatched request may incur charges even after a disconnect.

### Protocol and recovery

The same nine operations remain. Append `?scope=web` to readiness and every session operation for web sessions. Leave liveness unchanged. Access from the other scope returns 404. Both question POSTs require the JSON booleans `allow_remote_context=true` and `allow_web_search=true`. Missing consent returns 403 and invalid input returns 422. Omit the web field entirely for personal sessions.

Web streams use `v=2` and `web_search`. Personal streams retain v1. The shared graph forces the selected tool on the first call and disables tools on the last. Text follows validation and commit. Web citations use `[S1]` through `[S5]`. Snapshots retain only cited results in first-use order, with the original ref, title, HTTPS URL, excerpt, UTC retrieval time and `kind=web`. Retrieval time cannot establish publication date. Insufficient evidence yields a refusal. Only an explicit link click opens the external site.

Unready search returns 503, throttling 429, search timeouts 504 and invalid results or citations 502. After admission check the stream error. On disconnect use the original key with `GET /api/v1/sessions/{session_id}/requests/{request_id}?scope=web`. Never resubmit automatically. Both scopes share two in-flight slots. MongoDB owns the final state. Restart without the web flag to disable new searches while preserving reads. Keep the compatible reader when the database contains web records.

### Isolated checks

Run from the repository root. The tests use a synthetic index, simulated MongoDB, model transports and search provider. They exercise both model configurations with checkpoints on and off across the two cases. Live availability, cost and search quality need separate approval.

```powershell
uv run --locked --offline pytest -q test/test_stage7_web_integration.py test/test_web_api.py
```

## LLM Verification

Initialization check without sending a live model request:

```bash
uv run python -m scripts.test_llm
```

Live synchronous invocation:

```bash
uv run python -m scripts.test_llm --mode sync
```

Live asynchronous invocation:

```bash
uv run python -m scripts.test_llm --mode async
```

Multi-turn conversation verification:

```bash
uv run python -m scripts.test_llm --mode multi
```

## Tool Calling Verification

Default initialization check:

```bash
uv run python -m scripts.test_tool_calling
```

Verify a direct response from a tool-bound model:

```bash
uv run python -m scripts.test_tool_calling --mode direct --execution sync
```

Verify live single-tool calling:

```bash
uv run python -m scripts.test_tool_calling --mode tool --execution sync
```

Verify asynchronous tool calling:

```bash
uv run python -m scripts.test_tool_calling --mode tool --execution async
```

The default check mode does not send live model requests. Explicit direct, tool, and live LLM invocation modes access the configured model API and may incur charges.

The tool calling verification script checks model tool requests, actual tool execution, message replay, final responses, and token usage.

The add_numbers tool is intended solely for learning, automated testing, and tool calling verification. It is not a production knowledge-base tool.

## LangGraph Agent Verification

The default check mode initializes the model, tools, and compiled graph without sending a live model request:

```bash
uv run python -m scripts.test_agent
```

Use `--provider deepseek` or `--provider qwen` to override the provider for a verification run. If omitted, the configured provider is used. Before live verification, temporarily set `LLM_TEMPERATURE=0` and `LLM_MAX_RETRIES=0`, for example in a separate PowerShell session:

```powershell
$env:LLM_TEMPERATURE = "0"
$env:LLM_MAX_RETRIES = "0"
```

In Bash / Zsh, use `export LLM_TEMPERATURE=0 LLM_MAX_RETRIES=0`. Restore the original environment variables after verification (remove the temporary variables if they were previously unset, or close the separate session).

The following commands can be run as needed. **Direct and tool modes access live model APIs and may incur charges. Check each result before proceeding, stop on failure, and do not retry automatically.**

```bash
uv run python -m scripts.test_agent --provider deepseek --mode check
uv run python -m scripts.test_agent --provider deepseek --mode direct
uv run python -m scripts.test_agent --provider deepseek --mode tool

uv run python -m scripts.test_agent --provider qwen --mode check
uv run python -m scripts.test_agent --provider qwen --mode direct
uv run python -m scripts.test_agent --provider qwen --mode tool
```

| Mode | Model calls on the normal path | Tool executions | Expected result |
|---|---:|---:|---|
| check | 0 | 0 | Initialization PASS |
| direct | 1 | 0 | READY |
| tool | 2 | 1 | 579, AE1–AE7 all PASS |

Tool mode uses the test tool `add_numbers(123, 456)` to verify the complete tool calling loop: model tool request, Tools node, actual execution, ToolMessage, workflow loop, second-round message history, and final business result. The script also reports per-round, final-round, and accumulated token usage, distinguishing complete, partial, and unavailable statistics.

In live verification on December 15, 2026, `deepseek-flash` and `qwen4-max` each passed check, direct, and tool modes. AE1–AE7 passed for both providers. These results apply to the fixed verification scenarios and do not guarantee success for arbitrary models or inputs.

## Testing and Code Quality

The local default suite at `stage-7.4-complete` recorded **1346 passed, 2 deselected**. A full run needs MongoDB and Milvus connectivity and permission to create same-volume hard links.

Stage 3 integration tests:

```bash
uv run pytest test/test_stage3_integration.py -v
```

Stage 4 Agent verification script tests and HTTP-boundary integration tests:

```bash
uv run pytest test/test_agent_script.py -v
uv run pytest test/test_stage4_integration.py -v
```

Stage 4 integration tests keep the real configuration loader, model factory, SDK, LangGraph workflow, tool executor, and Agent entry point. They replace external responses at the asynchronous HTTP send boundary and block unintended network access. Normal paths, request isolation, error policies, and CLI verification run offline without calling live model APIs.

Run the default test suite:

```bash
uv run pytest -v
```

The default test suite does not access live LLM APIs. Some dependency verification tests require configured local MongoDB and Milvus services. Slow model-loading tests are excluded by default.

### Stage 7.1 acceptance

In PowerShell 7, put temporary files and uv, pytest, Ruff, mypy and Torch caches in a writable E-drive directory outside the repository. Windows must allow hard links on the same volume. The original 66 Stage 7.1 cases include eight integration cases and six tokenizer regressions. Eight new retrieval policy cases bring the group to 74. Integration uses synthetic documents, temporary indexes, in-process ASGI, the real Agent graph and mocked SDK responses.

The Stage 7.1 post-fix target was **1049 passed, 2 deselected, 0 skipped** (1041 from Stage 7.1 plus eight). First check that both MongoDB ping and Milvus collection listing pass on the VM. The default suite deselects two slow local-model tests. Live inference requires separate approval. Record actual counts and reasons for any failures or skips.

```powershell
uv run --locked --offline pytest test/test_personal_search_policy.py -v -rs --tb=short
uv run --locked --offline pytest test/test_stage7_personal_integration.py -v -rs --tb=short
uv run --locked --offline pytest test/test_business_index.py test/test_bge_token_alignment.py test/test_business_diagnostics.py test/test_business_calibration.py test/test_business_release.py test/test_stage7_personal_integration.py test/test_personal_search_policy.py -q -rs --tb=short
uv run --locked --offline pytest test/test_dependencies.py -k 'mongodb_ping or milvus_list_collections' -q -rs --tb=no
uv run --locked --offline pytest -q -rs --tb=short
```

### Stage 6 acceptance baseline

In PowerShell 7 point `TEMP`, `TMP`, `TMPDIR` and tool caches at a writable E-drive folder outside the repository. Stage 5B atomic report tests require hard-link permissions on Windows. Offline integration uses in-process ASGI, the real Agent graph and synthetic SDK responses. Run the 16 Stage 6.8 cases, the 152 Stage 6 cases (150 plus two Uvicorn checks) and the 60 cross-stage integration cases. These groups overlap.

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

Stage 6 closed with 975 passed and 2 deselected (823 + 152).

```powershell
uv run --locked --offline pytest test/test_dependencies.py -k 'mongodb_ping or milvus_list_collections' -v -rs
uv run --locked --offline pytest -q -rs --tb=short
```

### Stage 5B acceptance baseline

At Stage 5B closeout there were 16 integration cases, 44 across three stages and 160 in Stage 5B. The default run recorded 823 passed and 2 deselected. The following commands are historical. Run slow tests separately when local model loading is intended.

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

### Stage 5A Acceptance

```powershell
uv run pytest test/test_stage5a_integration.py -v
uv run pytest -q -rs
uv run mypy --platform win32 .
```

The 12 offline integration tests run the real CLI, ingestion service, repository, parsers and filesystem with substitutes at the MongoDB collection and HTTP transport boundaries. The combined Stage 5A suite contains 155 tests. With both database connectivity checks passing, the default regression target is 661 passed and 2 deselected. Live PDF verification requires separate consent.

### Stage 4 Acceptance Record

| Acceptance item | Result |
|---|---|
| Agent verification script offline tests | 32 passed |
| Stage 4 HTTP-boundary integration tests | 16 passed |
| Full default test suite | 535 passed, 2 deselected, 1 known warning |
| Live Agent verification (4.6) | 3 PASS results each for DeepSeek and Qwen |

The known warning is a FastAPI OpenTelemetry deprecation notice. These results record the stage milestone and do not guarantee compatibility with future dependency versions.

Code quality checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv lock --check
uv pip check
```

## Development Roadmap

| Stage | Description | Status |
|---|---|---|
| 0 | Technology selection and environment validation | Completed |
| 1 | Project structure and infrastructure | Completed |
| 2 | Unified LLM invocation layer | Completed |
| 3 | Tool Calling and Tool Registry | Completed |
| 4 | LangGraph single-agent loop | Completed |
| 5A | Document ingestion | Completed |
| 5B | Knowledge retrieval and citations | Completed |
| 6 | Local API and persistent sessions | Completed |
| 7.1 | Personal knowledge base publication and calibration | Completed |
| 7.2 | SSE chat and disconnect recovery | Completed |
| 7.3 | SQLite graph checkpoints | Completed |
| Frontend MVP | Local browser workspace | Completed |
| 7.4 | Optional web search with per-turn consent | Completed, off by default |

## Current Limitations

- P0 currently supports only a single-tool execution loop. Multi-tool collaboration is not implemented.
- KnowledgeAgent currently provides only an asynchronous execution entry point.
- SQLite records graph boundaries. Generation cannot resume after restart.
- One fixed user and one local worker. Each release needs local calibration and approval. Qinghe results apply only to its own dataset.
- The API serves JSON and SSE on loopback only. Multi-user authentication and multiple agents are out of scope.
- The project is under active development and has no formal release yet.

## Development Milestones

- `stage-1-complete`: Project structure and infrastructure
- `stage-2-complete`: Unified LLM invocation layer
- `stage-3-complete`: Tool Calling and Tool Registry
- `stage-4-complete`: LangGraph single-agent loop
- `stage-5a-complete`: Document ingestion and Manifest V1
- `stage-5b-complete` records retrieval and citations.
- `stage-6-complete` records persistent sessions and the local API at `bfd4801`.
- `stage-7.1-complete` records personal index publication and calibration at `9f0ff3c`.
- `stage-7.2-complete` records SSE and disconnect recovery at `68d9ef7`.
- `stage-7.3-complete` records SQLite graph checkpoints at `a6db043`.
- `stage-7.4-complete` records web search and session scope isolation at `62eccd7`.

Stage tags are development milestones rather than separate software releases.
