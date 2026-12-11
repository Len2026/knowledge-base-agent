# Knowledge Base Agent

English | [简体中文](README.md)

A personal knowledge-base-centered AI agent project built with Python, LangChain, and LangGraph. It is being developed incrementally to support LLM conversations, tool calling, knowledge retrieval, and session management.

> Current version: 0.1.0  
> Development status: Stage 3 completed. The P0 minimum viable product is still under development.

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
- [x] Automated testing and code quality checks

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Dependency management | uv |
| LLM framework | LangChain |
| Agent orchestration | LangGraph (production workflow pending) |
| Model providers | DeepSeek, Qwen |
| Data validation | Pydantic |
| HTTP clients | httpx, httpx2 |
| API framework | FastAPI (business endpoints pending) |
| Business database | MongoDB (connectivity verified, business layer pending) |
| Vector database | Milvus (connectivity verified, retrieval layer pending) |
| Testing | pytest |
| Code quality | Ruff, mypy |

## Project Structure

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Basic agent interfaces
│   ├── config/         # Application configuration
│   ├── core/           # Exceptions, logging, and infrastructure
│   ├── llm/            # Model factory and unified LLM invocation
│   └── tools/          # Tool registry, execution, and calling loop
├── scripts/            # Standalone verification scripts
├── test/               # Automated tests
├── .env.example        # Environment configuration template
├── main.py             # Application bootstrap
├── pyproject.toml      # Project configuration and dependencies
└── uv.lock             # Dependency lock file
```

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
Copy-Item .env.example .env
```

Linux / macOS:

```bash
cp .env.example .env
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

## Testing and Code Quality

Stage 3 integration tests:

```bash
uv run pytest test/test_stage3_integration.py -v
```

Run the default test suite:

```bash
uv run pytest -v
```

The default test suite does not access live LLM APIs. Some dependency verification tests require configured local MongoDB and Milvus services. Slow model-loading tests are excluded by default.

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
| 4 | LangGraph single-agent loop | Planned |
| 5A | Document ingestion | Planned |
| 5B | Knowledge-base retrieval | Planned |
| 6 | API and basic session management | Planned |

## Current Limitations

- Only a single-tool execution loop is supported. Multi-tool collaboration is not implemented.
- The production LangGraph agent workflow is not yet available.
- Document ingestion, knowledge retrieval, and source citations are not yet implemented.
- Production FastAPI conversation endpoints and persistent session management are not yet available.
- The project is under active development and has no formal release yet.

## Development Milestones

- `stage-1-complete`: Project structure and infrastructure
- `stage-2-complete`: Unified LLM invocation layer
- `stage-3-complete`: Tool Calling and Tool Registry

Stage tags are development milestones rather than separate software releases.