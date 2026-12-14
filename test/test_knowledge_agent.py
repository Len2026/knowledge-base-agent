"""KnowledgeAgent 统一执行入口专项测试。"""

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from knowledge_base_agent.agent import knowledge_agent as knowledge_agent_module
from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.prompts import DEFAULT_SYSTEM_PROMPT
from knowledge_base_agent.agent.protocol import (
    AgentContext,
    AgentProtocol,
    AgentResult,
)
from knowledge_base_agent.agent.state import AgentState, build_initial_state
from knowledge_base_agent.core.exceptions import (
    AgentError,
    LLMError,
    ToolError,
)
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers

pytestmark = pytest.mark.usefixtures("restore_logger")

TEST_QUERY = "private-agent-query-marker"
TEST_ANSWER = "private-agent-answer-marker"
TEST_CALL_ID = "private-agent-tool-call-marker"

CONCURRENT_TOOL_ANSWER = "CONCURRENT_TOOL_ANSWER"
CONCURRENT_DIRECT_ANSWER = "CONCURRENT_DIRECT_ANSWER"


class ScriptedModel:
    """按照预设顺序返回模型响应，并记录实际输入。"""

    def __init__(
        self,
        responses: list[AIMessage | BaseException],
    ) -> None:
        self._responses = list(responses)
        self.calls: list[list[BaseMessage]] = []

    async def respond(
        self,
        value: LanguageModelInput,
    ) -> AIMessage:
        """记录一次模型调用，并返回对应的预设响应。"""

        assert isinstance(value, list)

        messages: list[BaseMessage] = [
            message for message in value if isinstance(message, BaseMessage)
        ]

        assert len(messages) == len(value)

        self.calls.append(messages)

        index = len(self.calls) - 1

        if index >= len(self._responses):
            raise AssertionError("Unexpected model call")

        response = self._responses[index]

        if isinstance(response, BaseException):
            raise response

        return response


class RequestAwareModel:
    """根据请求内容返回响应，并同步两个请求的首轮模型调用。"""

    def __init__(
        self,
        *,
        tool_query: str,
        direct_query: str,
    ) -> None:
        assert tool_query != direct_query

        self.tool_query = tool_query
        self.direct_query = direct_query

        self.calls: list[list[BaseMessage]] = []

        self.calls_by_query: dict[
            str,
            list[list[BaseMessage]],
        ] = {
            tool_query: [],
            direct_query: [],
        }

        self.first_round_entered: set[str] = set()
        self.first_rounds_ready = asyncio.Event()

        self.tool_call_id = "kr05-concurrent-tool-call"

    async def respond(
        self,
        value: LanguageModelInput,
    ) -> AIMessage:
        """按照请求内容和请求内调用轮次返回响应。"""

        assert isinstance(value, list)

        messages: list[BaseMessage] = [
            message for message in value if isinstance(message, BaseMessage)
        ]

        assert len(messages) == len(value)

        human_messages = [message for message in messages if isinstance(message, HumanMessage)]

        assert len(human_messages) == 1

        query = human_messages[0].content

        assert isinstance(query, str)
        assert query in self.calls_by_query

        self.calls.append(messages)

        request_calls = self.calls_by_query[query]
        request_calls.append(messages)

        call_number = len(request_calls)

        if call_number == 1:
            assert len(messages) == 2

            self.first_round_entered.add(query)

            if self.first_round_entered == {
                self.tool_query,
                self.direct_query,
            }:
                self.first_rounds_ready.set()

            await self.first_rounds_ready.wait()

            if query == self.direct_query:
                return AIMessage(
                    content=CONCURRENT_DIRECT_ANSWER,
                )

            return AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(self.tool_call_id),
                ],
            )

        if query == self.tool_query and call_number == 2:
            assert len(messages) == 4

            tool_message = messages[-1]

            assert isinstance(tool_message, ToolMessage)
            assert tool_message.tool_call_id == self.tool_call_id
            assert tool_message.content == "579"

            return AIMessage(
                content=CONCURRENT_TOOL_ANSWER,
            )

        raise AssertionError("Unexpected request-specific model call")


class ObservedToolExecutor(ToolExecutor):
    """记录实际工具执行尝试及成功结果。"""

    def __init__(
        self,
        registry: ToolRegistry,
    ) -> None:
        super().__init__(registry)

        self.attempts: list[ToolCall] = []
        self.results: list[ToolMessage] = []

    async def aexecute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """记录工具尝试，并委托真实执行器完成执行。"""

        self.attempts.append(tool_call)

        result = await super().aexecute(tool_call)

        self.results.append(result)

        return result

    def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """KnowledgeAgent 异步路径不应调用同步执行入口。"""

        raise AssertionError("KnowledgeAgent unexpectedly called synchronous tool execution")


@dataclass
class AgentTestDependencies:
    """一次离线 KnowledgeAgent 测试所需的完整组件。"""

    agent: KnowledgeAgent
    model: ScriptedModel | RequestAwareModel
    client: LLMClient
    registry: ToolRegistry
    executor: ObservedToolExecutor


def make_dependencies(
    responses: list[AIMessage | BaseException] | None = None,
    *,
    request_model: RequestAwareModel | None = None,
) -> AgentTestDependencies:
    """组装真实 KnowledgeAgent 及完全离线的测试依赖。"""

    model: ScriptedModel | RequestAwareModel

    if request_model is None:
        assert responses is not None

        model = ScriptedModel(responses)

    else:
        assert responses is None

        model = request_model

    runnable = RunnableLambda(model.respond)

    client = LLMClient(runnable)

    registry = ToolRegistry()
    registry.register(add_numbers)

    executor = ObservedToolExecutor(registry)

    agent = KnowledgeAgent(
        client,
        executor,
    )

    return AgentTestDependencies(
        agent=agent,
        model=model,
        client=client,
        registry=registry,
        executor=executor,
    )


def make_context(
    *,
    session_id: str = "session_001",
    request_id: str = "request_001",
    user_id: str = "default_user",
    query: str = TEST_QUERY,
) -> AgentContext:
    """构造独立的合法 Agent 请求上下文。"""

    return AgentContext(
        session_id=session_id,
        request_id=request_id,
        user_id=user_id,
        query=query,
    )


def make_tool_call(
    call_id: str = TEST_CALL_ID,
    *,
    name: str = "add_numbers",
) -> ToolCall:
    """构造合法的测试工具请求。"""

    return {
        "name": name,
        "args": {
            "a": 123,
            "b": 456,
        },
        "id": call_id,
        "type": "tool_call",
    }


def make_tool_response(
    call_id: str = TEST_CALL_ID,
) -> AIMessage:
    """构造包含一个合法工具请求的模型响应。"""

    return AIMessage(
        content="",
        tool_calls=[
            make_tool_call(call_id),
        ],
    )


def make_final_response(
    content: str = TEST_ANSWER,
) -> AIMessage:
    """构造不包含工具请求的最终模型回答。"""

    return AIMessage(content=content)


def make_valid_final_state(
    context: AgentContext,
    *,
    answer: str = TEST_ANSWER,
) -> AgentState:
    """构造符合直接回答路径契约的合法最终状态。"""

    state = build_initial_state(context)

    state["messages"].append(make_final_response(answer))

    state["llm_calls"] = 1

    return state


@dataclass
class GraphInvocation:
    """记录一次 KnowledgeAgent 对图执行边界的调用。"""

    state: AgentState
    config: RunnableConfig


def patch_ainvoke(
    monkeypatch: pytest.MonkeyPatch,
    agent: KnowledgeAgent,
    *,
    outcome: object,
) -> list[GraphInvocation]:
    """替换编译图执行边界，注入指定结果或异常并记录调用。"""

    calls: list[GraphInvocation] = []

    async def fake_ainvoke(
        state: AgentState,
        *,
        config: RunnableConfig,
    ) -> object:
        calls.append(
            GraphInvocation(
                state=state,
                config=config,
            )
        )

        if isinstance(outcome, BaseException):
            raise outcome

        return outcome

    monkeypatch.setattr(
        agent._graph,
        "ainvoke",
        fake_ainvoke,
    )

    return calls


def assert_success_logs(
    caplog: pytest.LogCaptureFixture,
    *,
    expected_runs: int,
    forbidden_values: list[str],
) -> None:
    """验证正常执行的固定日志事件及日志隐私。"""

    records = [
        record for record in caplog.records if record.name == knowledge_agent_module.__name__
    ]

    messages = [record.getMessage() for record in records]

    assert len(records) == expected_runs * 2

    assert messages.count("KnowledgeAgent run started") == expected_runs

    assert messages.count("KnowledgeAgent run completed") == expected_runs

    assert all(record.levelno == logging.DEBUG for record in records)

    log_text = "\n".join(messages)

    for value in forbidden_values:
        assert value not in log_text


KL01_LOG = (
    logging.DEBUG,
    "KnowledgeAgent run started",
)

KL05_LOG = (
    logging.WARNING,
    "KnowledgeAgent run rejected: code=AGENT_RECURSION_LIMIT_EXCEEDED",
)


def assert_agent_boundary_logs(
    caplog: pytest.LogCaptureFixture,
    expected: list[tuple[int, str]],
) -> None:
    """验证 KnowledgeAgent 入口自身的日志序列。"""

    records = [
        record for record in caplog.records if record.name == knowledge_agent_module.__name__
    ]

    actual = [(record.levelno, record.getMessage()) for record in records]

    assert actual == expected


def test_knowledge_agent_implements_protocol() -> None:
    """验证 KnowledgeAgent 结构化实现协议，且仅提供异步执行入口。"""

    dependencies = make_dependencies([make_final_response()])

    agent: AgentProtocol = dependencies.agent

    assert isinstance(dependencies.agent, KnowledgeAgent)

    assert AgentProtocol not in KnowledgeAgent.__mro__

    assert inspect.iscoroutinefunction(dependencies.agent.run)

    public_methods = {
        name
        for name in dir(dependencies.agent)
        if not name.startswith("_") and callable(getattr(dependencies.agent, name))
    }

    assert public_methods == {"run"}

    context = make_context()

    result = asyncio.run(agent.run(context))

    assert isinstance(result, AgentResult)

    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.answer == TEST_ANSWER
    assert result.sources == []

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []


def test_knowledge_agent_builds_graph_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证构造时只编译一次图，后续请求复用同一个编译图。"""

    original_builder = knowledge_agent_module.build_agent_graph

    build_calls: list[tuple[LLMClient, ToolExecutor]] = []

    def observed_builder(
        client: LLMClient,
        executor: ToolExecutor,
    ) -> CompiledStateGraph[
        AgentState,
        None,
        AgentState,
        AgentState,
    ]:
        build_calls.append((client, executor))

        return original_builder(
            client,
            executor,
        )

    monkeypatch.setattr(
        knowledge_agent_module,
        "build_agent_graph",
        observed_builder,
    )

    dependencies = make_dependencies(
        [
            make_final_response("KB02_FIRST"),
            make_final_response("KB02_SECOND"),
        ]
    )

    agent = dependencies.agent

    assert len(build_calls) == 1

    received_client, received_executor = build_calls[0]

    assert received_client is dependencies.client
    assert received_executor is dependencies.executor

    original_graph = agent._graph

    assert isinstance(original_graph, CompiledStateGraph)
    assert original_graph.checkpointer is None

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    context_a = make_context(
        session_id="kb02-session-a",
        request_id="kb02-request-a",
        query="KB02_QUERY_A",
    )

    context_b = make_context(
        session_id="kb02-session-b",
        request_id="kb02-request-b",
        query="KB02_QUERY_B",
    )

    async def execute_runs() -> None:
        first_result = await agent.run(context_a)

        assert first_result.answer == "KB02_FIRST"
        assert first_result.request_id == context_a.request_id

        assert len(build_calls) == 1
        assert agent._graph is original_graph

        second_result = await agent.run(context_b)

        assert second_result.answer == "KB02_SECOND"
        assert second_result.request_id == context_b.request_id

        assert len(build_calls) == 1
        assert agent._graph is original_graph

    asyncio.run(execute_runs())

    assert len(build_calls) == 1

    assert len(dependencies.model.calls) == 2
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []


def test_knowledge_agent_passes_recursion_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证入口显式传入递归限制及正确初始化的请求状态。"""

    dependencies = make_dependencies([])

    context = make_context(
        session_id="kb03-session",
        request_id="kb03-request",
        user_id="kb03-user",
        query="KB03_QUERY",
    )

    final_state = make_valid_final_state(
        context,
        answer="KB03_ANSWER",
    )

    calls = patch_ainvoke(
        monkeypatch,
        dependencies.agent,
        outcome=final_state,
    )

    assert calls == []

    result = asyncio.run(dependencies.agent.run(context))

    assert len(calls) == 1

    invocation = calls[0]

    assert invocation.config == {
        "recursion_limit": 8,
    }

    initial_state = invocation.state

    assert set(initial_state) == {
        "session_id",
        "request_id",
        "user_id",
        "messages",
        "llm_calls",
        "tool_calls",
    }

    assert initial_state["session_id"] == context.session_id
    assert initial_state["request_id"] == context.request_id
    assert initial_state["user_id"] == context.user_id

    assert initial_state["llm_calls"] == 0
    assert initial_state["tool_calls"] == 0

    messages = initial_state["messages"]

    assert len(messages) == 2

    system_message = messages[0]
    human_message = messages[1]

    assert isinstance(system_message, SystemMessage)
    assert system_message.content == DEFAULT_SYSTEM_PROMPT

    assert isinstance(human_message, HumanMessage)
    assert human_message.content == context.query

    assert isinstance(result, AgentResult)

    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.answer == "KB03_ANSWER"
    assert result.sources == []

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []


def test_knowledge_agent_direct_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证真实图上的直接回答路径及成功日志。"""

    context = make_context(
        session_id="kr01-session",
        request_id="kr01-request",
        user_id="kr01-user",
        query="KR01_PRIVATE_QUERY",
    )

    answer = "KR01_PRIVATE_ANSWER"

    dependencies = make_dependencies([make_final_response(answer)])

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        result = asyncio.run(dependencies.agent.run(context))

    # 一、验证业务结果。
    assert isinstance(result, AgentResult)

    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.answer == answer
    assert result.sources == []

    # 二、验证模型调用。
    assert len(dependencies.model.calls) == 1

    messages = dependencies.model.calls[0]

    assert len(messages) == 2

    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == DEFAULT_SYSTEM_PROMPT

    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == context.query

    # 三、验证没有执行工具。
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 四、验证成功日志。
    agent_logs = [
        record for record in caplog.records if record.name == knowledge_agent_module.__name__
    ]

    assert [record.getMessage() for record in agent_logs] == [
        "KnowledgeAgent run started",
        "KnowledgeAgent run completed",
    ]

    assert all(record.levelno == logging.DEBUG for record in agent_logs)

    # 五、验证日志不泄露请求和回答内容。
    log_text = "\n".join(record.getMessage() for record in agent_logs)

    assert context.query not in log_text
    assert answer not in log_text
    assert context.session_id not in log_text
    assert context.request_id not in log_text
    assert context.user_id not in log_text


def test_knowledge_agent_tool_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证真实工具调用闭环及最终业务结果。"""

    context = make_context(
        session_id="kr02-session",
        request_id="kr02-request",
        user_id="kr02-user",
        query="KR02_PRIVATE_QUERY",
    )

    answer = "KR02_PRIVATE_ANSWER"

    dependencies = make_dependencies(
        [
            make_tool_response("kr02-tool-call"),
            make_final_response(answer),
        ]
    )

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        result = asyncio.run(dependencies.agent.run(context))

    # 一、业务结果。
    assert isinstance(result, AgentResult)

    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.answer == answer
    assert result.sources == []

    # 二、模型调用次数。
    assert len(dependencies.model.calls) == 2

    first_call = dependencies.model.calls[0]
    second_call = dependencies.model.calls[1]

    assert len(first_call) == 2
    assert len(second_call) == 4

    # 三、验证第二轮包含正确工具结果。
    tool_message = second_call[-1]

    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == "kr02-tool-call"
    assert tool_message.content == "579"

    # 四、验证工具实际执行一次。
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    attempt = dependencies.executor.attempts[0]

    assert attempt["name"] == "add_numbers"
    assert attempt["args"] == {
        "a": 123,
        "b": 456,
    }

    assert attempt["id"] == "kr02-tool-call"

    execution_result = dependencies.executor.results[0]

    assert execution_result.content == "579"
    assert execution_result.tool_call_id == "kr02-tool-call"

    # 五、日志。
    assert_success_logs(
        caplog,
        expected_runs=1,
        forbidden_values=[
            context.query,
            answer,
            context.session_id,
            context.request_id,
            context.user_id,
            "kr02-tool-call",
            "123",
            "456",
        ],
    )


def test_knowledge_agent_preserves_answer_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证最终回答内容原样保留。"""

    context = make_context(
        session_id="kr03-session",
        request_id="kr03-request",
        user_id="kr03-user",
        query="KR03_PRIVATE_QUERY",
    )

    answer = "\n  KR03_PRIVATE_ANSWER  \n"

    dependencies = make_dependencies([make_final_response(answer)])

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        result = asyncio.run(dependencies.agent.run(context))

    assert isinstance(result, AgentResult)

    # 必须完全一致，不能 strip、拼接或重新格式化。
    assert result.answer == answer

    assert result.answer.startswith("\n  ")
    assert result.answer.endswith("  \n")

    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.sources == []

    assert len(dependencies.model.calls) == 1

    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    assert_success_logs(
        caplog,
        expected_runs=1,
        forbidden_values=[
            context.query,
            answer,
            context.session_id,
            context.request_id,
            context.user_id,
        ],
    )


def test_knowledge_agent_isolates_sequential_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证同一 Agent 的连续请求相互隔离。"""

    context_a = make_context(
        session_id="kr04-session-a",
        request_id="kr04-request-a",
        user_id="kr04-user-a",
        query="KR04_PRIVATE_QUERY_A",
    )

    context_b = make_context(
        session_id="kr04-session-b",
        request_id="kr04-request-b",
        user_id="kr04-user-b",
        query="KR04_PRIVATE_QUERY_B",
    )

    answer_a = "KR04_PRIVATE_ANSWER_A"
    answer_b = "KR04_PRIVATE_ANSWER_B"

    dependencies = make_dependencies(
        [
            make_final_response(answer_a),
            make_final_response(answer_b),
        ]
    )

    agent = dependencies.agent
    original_graph = agent._graph

    async def execute_runs() -> tuple[AgentResult, AgentResult]:
        result_a = await agent.run(context_a)
        result_b = await agent.run(context_b)

        return result_a, result_b

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        result_a, result_b = asyncio.run(execute_runs())

    # 一、验证结果对应关系。
    assert result_a.session_id == context_a.session_id
    assert result_a.request_id == context_a.request_id
    assert result_a.answer == answer_a
    assert result_a.sources == []

    assert result_b.session_id == context_b.session_id
    assert result_b.request_id == context_b.request_id
    assert result_b.answer == answer_b
    assert result_b.sources == []

    # 二、验证模型调用。
    assert len(dependencies.model.calls) == 2

    messages_a = dependencies.model.calls[0]
    messages_b = dependencies.model.calls[1]

    assert len(messages_a) == 2
    assert len(messages_b) == 2

    assert messages_a[1].content == context_a.query
    assert messages_b[1].content == context_b.query

    assert context_b.query not in [message.content for message in messages_a]

    assert context_a.query not in [message.content for message in messages_b]

    # 三、验证编译图复用。
    assert agent._graph is original_graph

    # 四、验证工具没有执行。
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 五、验证两次请求各自产生日志。
    assert_success_logs(
        caplog,
        expected_runs=2,
        forbidden_values=[
            context_a.query,
            context_b.query,
            answer_a,
            answer_b,
            context_a.session_id,
            context_b.session_id,
            context_a.request_id,
            context_b.request_id,
        ],
    )


def test_knowledge_agent_isolates_concurrent_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证同一 Agent 的并发请求相互隔离。"""

    tool_query = "KR05_PRIVATE_TOOL_QUERY"
    direct_query = "KR05_PRIVATE_DIRECT_QUERY"

    tool_context = make_context(
        session_id="kr05-tool-session",
        request_id="kr05-tool-request",
        user_id="kr05-tool-user",
        query=tool_query,
    )

    direct_context = make_context(
        session_id="kr05-direct-session",
        request_id="kr05-direct-request",
        user_id="kr05-direct-user",
        query=direct_query,
    )

    request_model = RequestAwareModel(
        tool_query=tool_query,
        direct_query=direct_query,
    )

    dependencies = make_dependencies(
        request_model=request_model,
    )

    agent = dependencies.agent
    original_graph = agent._graph

    async def execute_concurrently() -> tuple[
        AgentResult,
        AgentResult,
    ]:
        return await asyncio.wait_for(
            asyncio.gather(
                agent.run(tool_context),
                agent.run(direct_context),
            ),
            timeout=10.0,
        )

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        tool_result, direct_result = asyncio.run(execute_concurrently())

    # 一、验证业务结果。
    assert tool_result.session_id == tool_context.session_id
    assert tool_result.request_id == tool_context.request_id

    assert tool_result.answer == CONCURRENT_TOOL_ANSWER
    assert tool_result.sources == []

    assert direct_result.session_id == direct_context.session_id
    assert direct_result.request_id == direct_context.request_id

    assert direct_result.answer == CONCURRENT_DIRECT_ANSWER
    assert direct_result.sources == []

    # 二、验证模型总调用次数。
    assert len(request_model.calls) == 3

    assert len(request_model.calls_by_query[tool_query]) == 2

    assert len(request_model.calls_by_query[direct_query]) == 1

    # 三、验证请求之间没有消息串扰。
    for messages in request_model.calls_by_query[tool_query]:
        human_messages = [message for message in messages if isinstance(message, HumanMessage)]

        assert len(human_messages) == 1
        assert human_messages[0].content == tool_query

        assert direct_query not in [message.content for message in messages]

    direct_messages = request_model.calls_by_query[direct_query][0]

    direct_human_messages = [
        message for message in direct_messages if isinstance(message, HumanMessage)
    ]

    assert len(direct_human_messages) == 1
    assert direct_human_messages[0].content == direct_query

    assert tool_query not in [message.content for message in direct_messages]

    # 四、验证工具调用路径。
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    attempt = dependencies.executor.attempts[0]

    assert attempt["name"] == "add_numbers"
    assert attempt["args"] == {
        "a": 123,
        "b": 456,
    }

    assert attempt["id"] == request_model.tool_call_id

    execution_result = dependencies.executor.results[0]

    assert execution_result.content == "579"
    assert execution_result.tool_call_id == request_model.tool_call_id

    # 五、验证图实例没有被重新构建。
    assert agent._graph is original_graph

    # 六、验证并发日志。
    assert_success_logs(
        caplog,
        expected_runs=2,
        forbidden_values=[
            tool_query,
            direct_query,
            CONCURRENT_TOOL_ANSWER,
            CONCURRENT_DIRECT_ANSWER,
            request_model.tool_call_id,
            tool_context.session_id,
            direct_context.session_id,
            tool_context.request_id,
            direct_context.request_id,
            "123",
            "456",
        ],
    )


def test_knowledge_agent_rejects_invalid_context(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法请求上下文在图执行前被拒绝且零日志。"""

    dependencies = make_dependencies([])

    calls = patch_ainvoke(
        monkeypatch,
        dependencies.agent,
        outcome=make_valid_final_state(make_context()),
    )

    invalid_contexts: list[tuple[str, object]] = [
        ("none", None),
        ("wrong_type", object()),
        ("blank_session_id", make_context(session_id="   ")),
        ("blank_request_id", make_context(request_id="   ")),
        ("blank_user_id", make_context(user_id="   ")),
        ("blank_query", make_context(query=" \t\n ")),
    ]

    run: Callable[..., Awaitable[AgentResult]] = dependencies.agent.run

    with caplog.at_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    ):
        for _name, invalid_context in invalid_contexts:

            async def invoke(
                context: object = invalid_context,
            ) -> AgentResult:
                return await run(context)

            with pytest.raises(AgentError) as exc_info:
                asyncio.run(invoke())

            assert exc_info.value.code == "INVALID_AGENT_CONTEXT"

    assert calls == []
    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    assert not [
        record for record in caplog.records if record.name == knowledge_agent_module.__name__
    ]


def assert_rejection_logs(
    caplog: pytest.LogCaptureFixture,
    *,
    code: str,
) -> None:
    """验证 Agent 拒绝请求时的固定日志。"""

    records = [
        record for record in caplog.records if record.name == knowledge_agent_module.__name__
    ]

    assert [(record.levelno, record.getMessage()) for record in records] == [
        (
            logging.DEBUG,
            "KnowledgeAgent run started",
        ),
        (
            logging.WARNING,
            f"KnowledgeAgent run rejected: code={code}",
        ),
    ]


def test_knowledge_agent_rejects_invalid_state_shape(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证最终状态字段集合不多不少。"""

    context = make_context()
    dependencies = make_dependencies([])

    baseline = make_valid_final_state(context)

    missing_field: dict[str, object] = dict(baseline)
    del missing_field["tool_calls"]

    extra_field: dict[str, object] = dict(baseline)
    extra_field["unexpected"] = "unexpected-value"

    for raw_state in (missing_field, extra_field):
        calls = patch_ainvoke(
            monkeypatch,
            dependencies.agent,
            outcome=raw_state,
        )

        with caplog.at_level(
            logging.DEBUG,
            logger=knowledge_agent_module.__name__,
        ):
            with pytest.raises(AgentError) as exc_info:
                asyncio.run(dependencies.agent.run(context))

        assert exc_info.value.code == "INVALID_AGENT_STATE"
        assert len(calls) == 1

        assert_rejection_logs(
            caplog,
            code="INVALID_AGENT_STATE",
        )

        caplog.clear()

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []


def test_knowledge_agent_rejects_invalid_state_identifiers(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证最终状态三个业务标识与请求上下文一致。"""

    context = make_context()
    dependencies = make_dependencies([])

    identifier_cases = [
        ("blank_session", "session_id", " "),
        ("mismatch_session", "session_id", "other-session"),
        ("blank_request", "request_id", " "),
        ("mismatch_request", "request_id", "other-request"),
        ("blank_user", "user_id", " "),
        ("mismatch_user", "user_id", "other-user"),
    ]

    for _name, field, invalid_value in identifier_cases:
        raw_state: dict[str, object] = dict(make_valid_final_state(context))
        raw_state[field] = invalid_value

        calls = patch_ainvoke(
            monkeypatch,
            dependencies.agent,
            outcome=raw_state,
        )

        with caplog.at_level(
            logging.DEBUG,
            logger=knowledge_agent_module.__name__,
        ):
            with pytest.raises(AgentError) as exc_info:
                asyncio.run(dependencies.agent.run(context))

        assert exc_info.value.code == "INVALID_AGENT_STATE"
        assert len(calls) == 1

        assert_rejection_logs(
            caplog,
            code="INVALID_AGENT_STATE",
        )

        caplog.clear()

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []


def test_knowledge_agent_rejects_invalid_state_counters(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证最终状态调用计数类型、范围与组合。"""

    context = make_context()
    dependencies = make_dependencies([])

    counter_cases: list[tuple[str, str, object]] = [
        ("llm_bool", "llm_calls", True),
        ("tool_bool", "tool_calls", False),
        ("llm_zero", "llm_calls", 0),
        ("tool_overflow", "tool_calls", 2),
        ("unsupported_1_1", "tool_calls", 1),
        ("unsupported_2_0", "llm_calls", 2),
    ]

    for _name, field, invalid_value in counter_cases:
        raw_state: dict[str, object] = dict(make_valid_final_state(context))
        raw_state[field] = invalid_value

        calls = patch_ainvoke(
            monkeypatch,
            dependencies.agent,
            outcome=raw_state,
        )

        with caplog.at_level(
            logging.DEBUG,
            logger=knowledge_agent_module.__name__,
        ):
            with pytest.raises(AgentError) as exc_info:
                asyncio.run(dependencies.agent.run(context))

        assert exc_info.value.code == "INVALID_AGENT_STATE"
        assert len(calls) == 1

        assert_rejection_logs(
            caplog,
            code="INVALID_AGENT_STATE",
        )

        caplog.clear()

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []


def test_knowledge_agent_rejects_invalid_state_messages(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证最终状态 messages 是非空消息列表。"""

    context = make_context()
    dependencies = make_dependencies([])

    baseline = make_valid_final_state(context)

    empty_messages: dict[str, object] = dict(baseline)
    empty_messages["messages"] = []

    tuple_messages: dict[str, object] = dict(baseline)
    tuple_messages["messages"] = tuple(baseline["messages"])

    invalid_element: dict[str, object] = dict(baseline)
    invalid_element["messages"] = [
        baseline["messages"][0],
        "invalid-message",
    ]

    for raw_state in (
        empty_messages,
        tuple_messages,
        invalid_element,
    ):
        calls = patch_ainvoke(
            monkeypatch,
            dependencies.agent,
            outcome=raw_state,
        )

        with caplog.at_level(
            logging.DEBUG,
            logger=knowledge_agent_module.__name__,
        ):
            with pytest.raises(AgentError) as exc_info:
                asyncio.run(dependencies.agent.run(context))

        assert exc_info.value.code == "INVALID_AGENT_STATE"
        assert len(calls) == 1

        assert_rejection_logs(
            caplog,
            code="INVALID_AGENT_STATE",
        )

        caplog.clear()

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []


def test_knowledge_agent_rejects_invalid_final_response(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证最终回答必须是无工具请求的非空文本。"""

    context = make_context()
    dependencies = make_dependencies([])

    invalid_tool_call: InvalidToolCall = {
        "name": "add_numbers",
        "args": "invalid-json",
        "id": "kv06-invalid-tool-call",
        "error": "Invalid JSON",
        "type": "invalid_tool_call",
    }

    invalid_final_messages: list[tuple[str, BaseMessage]] = [
        (
            "human_message",
            HumanMessage(content="human"),
        ),
        (
            "tool_message",
            ToolMessage(
                content="tool result",
                tool_call_id="kv06-tool-call",
            ),
        ),
        (
            "valid_tool_request",
            make_tool_response("kv06-valid-tool-call"),
        ),
        (
            "invalid_tool_request",
            AIMessage(
                content="",
                invalid_tool_calls=[invalid_tool_call],
            ),
        ),
        (
            "empty_string",
            make_final_response(""),
        ),
        (
            "whitespace",
            make_final_response("   "),
        ),
        (
            "newline_tab",
            make_final_response("\n\t\r\n"),
        ),
        (
            "empty_list",
            AIMessage(content=[]),
        ),
        (
            "structured_list",
            AIMessage(
                content=[
                    {
                        "type": "text",
                        "text": "KV06_STRUCTURED_CONTENT",
                    }
                ]
            ),
        ),
    ]

    baseline = make_valid_final_state(context)

    for _name, invalid_final_message in invalid_final_messages:
        raw_state: dict[str, object] = dict(baseline)
        raw_state["messages"] = [
            *baseline["messages"][:-1],
            invalid_final_message,
        ]

        calls = patch_ainvoke(
            monkeypatch,
            dependencies.agent,
            outcome=raw_state,
        )

        with caplog.at_level(
            logging.DEBUG,
            logger=knowledge_agent_module.__name__,
        ):
            with pytest.raises(AgentError) as exc_info:
                asyncio.run(dependencies.agent.run(context))

        assert exc_info.value.code == "AGENT_INVALID_FINAL_RESPONSE"
        assert len(calls) == 1

        assert_rejection_logs(
            caplog,
            code="AGENT_INVALID_FINAL_RESPONSE",
        )

        caplog.clear()

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []


def test_knowledge_agent_maps_recursion_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX01：递归异常转换为 AgentError，并保留原始 cause。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    dependencies = make_dependencies([])

    original_error = GraphRecursionError("private-recursion-error-marker")

    calls = patch_ainvoke(
        monkeypatch,
        dependencies.agent,
        outcome=original_error,
    )

    with pytest.raises(AgentError) as exc_info:
        asyncio.run(dependencies.agent.run(make_context()))

    assert exc_info.value.code == "AGENT_RECURSION_LIMIT_EXCEEDED"

    assert exc_info.value.__cause__ is original_error

    assert len(calls) == 1

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    assert_agent_boundary_logs(
        caplog,
        [
            KL01_LOG,
            KL05_LOG,
        ],
    )


def test_knowledge_agent_propagates_llm_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX02：第一轮和第二轮模型异常均原样传播。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    first_error = LLMError(
        message="模型第一轮调用失败",
        code="LLM_TIMEOUT",
    )

    second_error = LLMError(
        message="模型第二轮调用失败",
        code="LLM_REQUEST_ERROR",
    )

    cases: list[
        tuple[
            str,
            list[AIMessage | BaseException],
            LLMError,
            int,
            int,
            int,
        ]
    ] = [
        (
            "first_round",
            [first_error],
            first_error,
            1,
            0,
            0,
        ),
        (
            "second_round",
            [
                make_tool_response(),
                second_error,
            ],
            second_error,
            2,
            1,
            1,
        ),
    ]

    for (
        scenario,
        responses,
        original_error,
        expected_model_calls,
        expected_tool_attempts,
        expected_tool_results,
    ) in cases:
        caplog.clear()

        dependencies = make_dependencies(responses)

        with pytest.raises(LLMError) as exc_info:
            asyncio.run(dependencies.agent.run(make_context()))

        assert exc_info.value is original_error

        assert exc_info.value.code == original_error.code

        assert len(dependencies.model.calls) == expected_model_calls

        assert len(dependencies.executor.attempts) == expected_tool_attempts

        assert len(dependencies.executor.results) == expected_tool_results

        assert_agent_boundary_logs(
            caplog,
            [KL01_LOG],
        )


def test_knowledge_agent_propagates_tool_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX03：未注册工具及非法参数异常原样传播。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    invalid_args_call: ToolCall = {
        "name": "add_numbers",
        "args": {
            "a": "not-an-integer",
            "b": 456,
        },
        "id": "kx03-invalid-args-call",
        "type": "tool_call",
    }

    cases: list[tuple[str, AIMessage, str]] = [
        (
            "unregistered_tool",
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(name="missing_tool"),
                ],
            ),
            "TOOL_NOT_FOUND",
        ),
        (
            "invalid_arguments",
            AIMessage(
                content="",
                tool_calls=[
                    invalid_args_call,
                ],
            ),
            "INVALID_TOOL_ARGUMENTS",
        ),
    ]

    for scenario, response, expected_code in cases:
        caplog.clear()

        dependencies = make_dependencies([response])

        with pytest.raises(ToolError) as exc_info:
            asyncio.run(dependencies.agent.run(make_context()))

        assert exc_info.value.code == expected_code

        assert len(dependencies.model.calls) == 1

        assert len(dependencies.executor.attempts) == 1

        assert dependencies.executor.results == []

        if expected_code == "INVALID_TOOL_ARGUMENTS":
            assert isinstance(
                exc_info.value.__cause__,
                ValidationError,
            )

        else:
            assert exc_info.value.__cause__ is None

        assert_agent_boundary_logs(
            caplog,
            [KL01_LOG],
        )


def test_knowledge_agent_propagates_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX04：未知异常保持原始类型及对象身份。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    dependencies = make_dependencies([])

    original_error = RuntimeError("private-unexpected-error-marker")

    calls = patch_ainvoke(
        monkeypatch,
        dependencies.agent,
        outcome=original_error,
    )

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(dependencies.agent.run(make_context()))

    assert exc_info.value is original_error

    assert not isinstance(exc_info.value, AgentError)

    assert len(calls) == 1

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    assert_agent_boundary_logs(
        caplog,
        [KL01_LOG],
    )


def test_knowledge_agent_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX05：图执行入口的取消异常原样传播。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    dependencies = make_dependencies([])

    original_cancellation = asyncio.CancelledError("private-direct-cancellation-marker")

    calls = patch_ainvoke(
        monkeypatch,
        dependencies.agent,
        outcome=original_cancellation,
    )

    with pytest.raises(asyncio.CancelledError) as exc_info:
        asyncio.run(dependencies.agent.run(make_context()))

    assert exc_info.value is original_cancellation

    assert len(calls) == 1

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    assert_agent_boundary_logs(
        caplog,
        [KL01_LOG],
    )


async def cancel_active_run(
    agent: KnowledgeAgent,
    started: asyncio.Event,
) -> None:
    """等待节点开始执行，然后取消 Agent 任务。"""

    task = asyncio.create_task(agent.run(make_context()))

    try:
        await asyncio.wait_for(
            started.wait(),
            timeout=2,
        )

        assert task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    finally:
        if not task.done():
            task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass


def test_knowledge_agent_propagates_node_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """KX06：真实模型节点和工具节点取消均不被包装。"""

    caplog.set_level(
        logging.DEBUG,
        logger=knowledge_agent_module.__name__,
    )

    async def cancel_active_run(
        agent: KnowledgeAgent,
        started: asyncio.Event,
    ) -> None:
        task = asyncio.create_task(agent.run(make_context()))

        try:
            await asyncio.wait_for(
                started.wait(),
                timeout=2,
            )

            assert task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        finally:
            if not task.done():
                task.cancel()

            try:
                await task
            except asyncio.CancelledError:
                pass

    # 场景一：模型节点取消。
    async def model_case() -> tuple[int, int]:
        model_started = asyncio.Event()

        async def blocking_model(
            messages: LanguageModelInput,
        ) -> AIMessage:
            model_started.set()

            await asyncio.Event().wait()

            return AIMessage(content="unreachable")

        client = LLMClient(RunnableLambda(blocking_model))

        registry = ToolRegistry()
        registry.register(add_numbers)

        executor = ObservedToolExecutor(registry)

        agent = KnowledgeAgent(
            client,
            executor,
        )

        await cancel_active_run(
            agent,
            model_started,
        )

        return (
            len(executor.attempts),
            len(executor.results),
        )

    caplog.clear()

    model_attempts, model_results = asyncio.run(model_case())

    assert model_attempts == 0
    assert model_results == 0

    assert_agent_boundary_logs(
        caplog,
        [KL01_LOG],
    )

    # 场景二：工具节点取消。
    async def tool_case() -> tuple[int, int, int]:
        tool_started = asyncio.Event()

        async def request_tool(
            messages: LanguageModelInput,
        ) -> AIMessage:
            return make_tool_response()

        client = LLMClient(RunnableLambda(request_tool))

        registry = ToolRegistry()
        registry.register(add_numbers)

        executor = ObservedToolExecutor(registry)

        async def blocking_tool(
            tool_call: ToolCall,
        ) -> ToolMessage:
            executor.attempts.append(tool_call)

            tool_started.set()

            await asyncio.Event().wait()

            raise AssertionError("Unreachable")

        monkeypatch.setattr(
            executor,
            "aexecute",
            blocking_tool,
        )

        agent = KnowledgeAgent(
            client,
            executor,
        )

        await cancel_active_run(
            agent,
            tool_started,
        )

        return (
            len(executor.attempts),
            len(executor.results),
            1,
        )

    caplog.clear()

    tool_attempts, tool_results, expected_model_calls = asyncio.run(tool_case())

    assert expected_model_calls == 1
    assert tool_attempts == 1
    assert tool_results == 0

    assert_agent_boundary_logs(
        caplog,
        [KL01_LOG],
    )
