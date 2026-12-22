# Knowledge Base Agent

English | [简体中文](README.md)

A personal knowledge-base-centered AI agent project built with Python, LangChain, and LangGraph. It is being developed incrementally to support LLM conversations, tool calling, knowledge retrieval, and session management.

> Current version: 0.1.0  
> Stage 5B implements isolated retrieval and Agent citations. P0 APIs and session management are still in development.

## Overview

Knowledge Base Agent is designed for personal knowledge management and intelligent question answering. Its goal is to build an AI agent capable of understanding user queries, selecting tools, retrieving relevant documents, and providing source citations.

The project follows an incremental development approach, starting with application infrastructure and unified LLM invocation before moving toward agent workflows, knowledge retrieval, and API services.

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
| API framework | FastAPI (business endpoints pending) |
| Business database | MongoDB (document metadata and ingestion state) |
| Vector database | Milvus 2.5.5 with PyMilvus 3.0.4 |
| Testing | pytest |
| Code quality | Ruff, mypy |

## Project Structure

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Agent interfaces, state, nodes, routing, graph, and entry point
│   ├── config/         # Application configuration
│   ├── bootstrap/      # Retrieval agent assembly
│   ├── core/           # Exceptions, logging, and infrastructure
│   ├── documents/      # Models, repository, parsers, local storage and ingestion service
│   ├── integrations/   # MinerU, BGE, Milvus
│   ├── llm/            # Model factory and unified LLM invocation
│   ├── retrieval/      # Chunking, indexing, search and evaluation
│   └── tools/          # Tool registry, execution, and calling loop
├── eval/stage5b/       # Qinghe corpus, development and fixed questions
├── scripts/            # Import, index, search, evaluation and verification CLIs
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

`KnowledgeAgent(client, executor)` constructs and reuses a real compiled LangGraph graph. The asynchronous `await agent.run(context)` entry point accepts an `AgentContext` and returns an `AgentResult`. Each invocation builds independent initial state. There is no checkpointer or conversation history retained across requests at this stage.

| Runtime constraint | Current value |
|---|---:|
| `MAX_LLM_CALLS` | 2 |
| `MAX_TOOL_CALLS` | 1 |
| `GRAPH_RECURSION_LIMIT` | 8 |

Direct answers use one model call. A successful tool loop uses two model calls and one tool execution. In retrieval mode, only verified evidence cited in the final answer enters `AgentResult.sources`. Direct answers and abstentions have an empty list. Invalid citations and repeated tool calls fail.

## Getting Started

### 1. Requirements

- Python 3.11
- uv
- Git

### 2. Clone the Repository

```bash
git clone https://github.com/Len2026/knowledge-base-agent.git
cd knowledge-base-agent
```

### 3. Install Dependencies

```bash
uv sync --locked
```

### 4. Configure Environment Variables

Windows PowerShell:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Linux / macOS:

```bash
cp -n .env.example .env
```

Configure the API keys, model names, and base URLs according to your model provider.

DeepSeek:

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

Qwen:

```dotenv
DASHSCOPE_API_KEY=
QWEN_MODEL=qwen4-max
DASHSCOPE_BASE_URL=
```

Once both providers are configured, switch between them by changing only `LLM_PROVIDER`.

Never commit a `.env` file containing real API keys.

### 5. Initialize the Application

```bash
uv run python main.py
```

The current entry point initializes application configuration and infrastructure. A production API server has not yet been implemented.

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

**`COMPLETED` means only that Stage 5A artifacts are ready. Chunking, embedding, indexing and search are separate Stage 5B operations.** Stage 5B reads only the current attempt referenced by a completed record for the current user. Validate with `LocalStorage.validate_artifacts` and cross-check document ID, user, attempt and source fingerprint. Stop on any inconsistency. Never fall back to scanning historical directories. MongoDB stores only business data in P0. SQLite checkpointing is planned for P1 and MinIO for P2.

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
| `business` | `index_documents` allows only read-only `--plan`. `ask_knowledge` needs an active business build, a separate `agent-calibration.json` and explicit consent. Evaluation reports cannot serve as that file |
| `acceptance` | Rehearse build, activation, status and rollback with `index_documents`. Use `search_knowledge --profile acceptance --diagnose` for uncalibrated diagnostics only |
| `eval` | `evaluate_retrieval` requires the dedicated settings below and Milvus database `kba_stage5b_eval`. The guard expects MongoDB port 27017 and Milvus port 19530 on VM `192.168.10.150` |

Validate personal data separately on at least three positive and two negative examples. The business CLI does not publish calibration records or write indexes. Keep profiles separate and never edit an active pointer manually.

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

### Stage 5B acceptance

There are 16 integration tests, 44 across Stages 4, 5A and 5B, and 160 in the Stage 5B suite. The default target is 823 passed, 2 deselected and 0 skipped, including two tokenizers dependency checks added in 5B.4. Export database settings and local model paths into the test process. Run both slow model tests separately. Both live database checks must pass.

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
| 5B | Knowledge retrieval and citations | Implemented, subject to acceptance gates |
| 6 | API and basic session management | Planned |

## Current Limitations

- P0 currently supports only a single-tool execution loop. Multi-tool collaboration is not implemented.
- KnowledgeAgent currently provides only an asynchronous execution entry point.
- Checkpointing and persistent cross-request memory are not yet implemented.
- A single fixed user is supported. Business index writes and calibration publication are unavailable through the CLI. Validate personal data separately.
- Production FastAPI conversation endpoints and persistent session management are not yet available.
- The project is under active development and has no formal release yet.

## Development Milestones

- `stage-1-complete`: Project structure and infrastructure
- `stage-2-complete`: Unified LLM invocation layer
- `stage-3-complete`: Tool Calling and Tool Registry
- `stage-4-complete`: LangGraph single-agent loop
- `stage-5a-complete`: Document ingestion and Manifest V1
- Create `stage-5b-complete` only after retrieval, live Agent checks, manual citation review and full regression pass.

Stage tags are development milestones rather than separate software releases.
