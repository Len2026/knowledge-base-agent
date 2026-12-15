# Knowledge Base Agent

English | [简体中文](README.md)

A personal knowledge-base-centered AI agent project built with Python, LangChain, and LangGraph. It is being developed incrementally to support LLM conversations, tool calling, knowledge retrieval, and session management.

> Current version: 0.1.0  
> Development status: Stage 4 completed. The P0 minimum viable product is still under development.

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
| Business database | MongoDB (connectivity verified, business layer pending) |
| Vector database | Milvus (connectivity verified, retrieval layer pending) |
| Testing | pytest |
| Code quality | Ruff, mypy |

## Project Structure

```text
knowledge-base-agent/
├── knowledge_base_agent/
│   ├── agent/          # Agent interfaces, state, nodes, routing, graph, and entry point
│   ├── config/         # Application configuration
│   ├── core/           # Exceptions, logging, and infrastructure
│   ├── llm/            # Model factory and unified LLM invocation
│   └── tools/          # Tool registry, execution, and calling loop
├── scripts/            # Standalone LLM, Tool Calling, and Agent verification scripts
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

The normal direct response path invokes the model once; the single-tool path invokes it twice and executes one tool. Invalid tool requests, repeated tool requests, and invalid final answers are rejected at their respective boundaries. `AgentResult.sources` is currently always `[]`; knowledge retrieval and source citations are planned for later stages.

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
| 5A | Document ingestion | Planned |
| 5B | Knowledge-base retrieval | Planned |
| 6 | API and basic session management | Planned |

## Current Limitations

- P0 currently supports only a single-tool execution loop. Multi-tool collaboration is not implemented.
- KnowledgeAgent currently provides only an asynchronous execution entry point.
- Checkpointing and persistent cross-request memory are not yet implemented.
- Document ingestion, knowledge retrieval, and source citations are not yet implemented. `AgentResult.sources` is currently always `[]`.
- Production FastAPI conversation endpoints and persistent session management are not yet available.
- The project is under active development and has no formal release yet.

## Development Milestones

- `stage-1-complete`: Project structure and infrastructure
- `stage-2-complete`: Unified LLM invocation layer
- `stage-3-complete`: Tool Calling and Tool Registry
- `stage-4-complete`: LangGraph single-agent loop

Stage tags are development milestones rather than separate software releases.
