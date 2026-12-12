"""LangGraph 单 Agent 循环工作流专项测试。"""

import asyncio
from copy import deepcopy
from dataclasses import dataclass

import httpx2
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
from langgraph.errors import GraphRecursionError, NodeCancelledError
from langgraph.graph.state import CompiledStateGraph
from openai import APIConnectionError
from pydantic import ValidationError

from knowledge_base_agent.agent.graph import build_agent_graph
from knowledge_base_agent.agent.protocol import AgentContext
from knowledge_base_agent.agent.state import (
    GRAPH_RECURSION_LIMIT,
    AgentState,
    build_initial_state,
)
from knowledge_base_agent.core.exceptions import LLMError, ToolError
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers

pytestmark = pytest.mark.usefixtures("restore_logger")

TEST_QUERY = "private-graph-query-marker"
TEST_PROMPT = "private-graph-prompt-marker"
TEST_CALL_ID = "private-graph-call-id-marker"
INVALID_JSON_MARKER = "private-graph-invalid-json-marker"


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

        self.tool_call_id = "gs02-concurrent-tool-call"

    async def respond(
        self,
        value: LanguageModelInput,
    ) -> AIMessage:
        """按照请求内容和该请求的调用轮次返回响应。"""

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
                    content="CONCURRENT_DIRECT_ANSWER",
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
                content="CONCURRENT_TOOL_ANSWER",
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
        """正式异步图不应调用同步工具执行入口。"""

        raise AssertionError("Graph unexpectedly called synchronous tool execution")


@dataclass
class GraphTestDependencies:
    """一次离线图测试所需的完整组件。"""

    graph: CompiledStateGraph[
        AgentState,
        None,
        AgentState,
        AgentState,
    ]
    model: ScriptedModel | RequestAwareModel
    client: LLMClient
    registry: ToolRegistry
    executor: ObservedToolExecutor


def make_dependencies(
    responses: list[AIMessage | BaseException] | None = None,
    *,
    request_model: RequestAwareModel | None = None,
) -> GraphTestDependencies:
    """组装真实图及完全离线的测试依赖。"""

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

    graph = build_agent_graph(
        client,
        executor,
    )

    return GraphTestDependencies(
        graph=graph,
        model=model,
        client=client,
        registry=registry,
        executor=executor,
    )


def make_initial_state(
    *,
    session_id: str = "session_001",
    request_id: str = "request_001",
    user_id: str = "default_user",
    query: str = TEST_QUERY,
) -> AgentState:
    """构造独立的合法图输入状态。"""

    context = AgentContext(
        session_id=session_id,
        request_id=request_id,
        user_id=user_id,
        query=query,
    )

    return build_initial_state(
        context,
        system_prompt=TEST_PROMPT,
    )


def make_tool_call(
    call_id: str = TEST_CALL_ID,
    *,
    name: str = "add_numbers",
) -> ToolCall:
    """构造合法的工具请求。"""

    return {
        "name": name,
        "args": {
            "a": 123,
            "b": 456,
        },
        "id": call_id,
        "type": "tool_call",
    }


def make_invalid_tool_call(
    call_id: str,
) -> InvalidToolCall:
    """构造用于策略异常测试的非法工具请求。"""

    return {
        "name": "add_numbers",
        "args": INVALID_JSON_MARKER,
        "id": call_id,
        "error": "Invalid JSON",
        "type": "invalid_tool_call",
    }


def make_tool_response(
    valid_count: int = 1,
    *,
    invalid_count: int = 0,
    content: str = "",
) -> AIMessage:
    """构造包含指定工具请求数量的模型响应。"""

    valid_calls = [make_tool_call(f"{TEST_CALL_ID}-{index}") for index in range(valid_count)]

    invalid_calls = [
        make_invalid_tool_call(f"invalid-call-{index}") for index in range(invalid_count)
    ]

    return AIMessage(
        content=content,
        tool_calls=valid_calls,
        invalid_tool_calls=invalid_calls,
    )


def make_final_response(
    content: str = "579",
) -> AIMessage:
    """构造不包含工具请求的最终模型回答。"""

    return AIMessage(content=content)


def validate_graph_result(
    result: object,
) -> AgentState:
    """校验测试中的图输出，并构造明确类型的状态。"""

    assert isinstance(result, dict)

    assert set(result) == {
        "session_id",
        "request_id",
        "user_id",
        "messages",
        "llm_calls",
        "tool_calls",
    }

    session_id: object = result["session_id"]
    request_id: object = result["request_id"]
    user_id: object = result["user_id"]

    assert isinstance(session_id, str)
    assert isinstance(request_id, str)
    assert isinstance(user_id, str)

    assert session_id.strip()
    assert request_id.strip()
    assert user_id.strip()

    llm_calls: object = result["llm_calls"]
    tool_calls: object = result["tool_calls"]

    assert type(llm_calls) is int
    assert type(tool_calls) is int

    assert llm_calls >= 0
    assert tool_calls >= 0

    raw_messages: object = result["messages"]

    assert isinstance(raw_messages, list)

    messages: list[BaseMessage] = [
        message for message in raw_messages if isinstance(message, BaseMessage)
    ]

    assert len(messages) == len(raw_messages)
    assert messages

    return {
        "session_id": session_id,
        "request_id": request_id,
        "user_id": user_id,
        "messages": messages,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
    }


@dataclass
class GraphRunResult:
    """保留框架原始输出及经过验证的测试状态。"""

    raw_result: object
    state: AgentState


async def run_graph(
    graph: CompiledStateGraph[
        AgentState,
        None,
        AgentState,
        AgentState,
    ],
    state: AgentState,
    *,
    recursion_limit: int = GRAPH_RECURSION_LIMIT,
) -> GraphRunResult:
    """使用明确的运行配置异步执行真实编译图。"""

    config: RunnableConfig = {
        "recursion_limit": recursion_limit,
    }

    raw_result: object = await graph.ainvoke(
        state,
        config=config,
    )

    validated_state = validate_graph_result(raw_result)

    return GraphRunResult(
        raw_result=raw_result,
        state=validated_state,
    )


def snapshot_state(
    state: AgentState,
) -> dict[str, object]:
    """保存状态字段及完整消息数据，用于不变性检查。"""

    snapshot: dict[str, object] = dict(state)

    snapshot["messages"] = [message.model_dump() for message in state["messages"]]

    return deepcopy(snapshot)


def get_raw_messages(
    result: GraphRunResult,
) -> object:
    """读取框架实际返回的消息列表对象。"""

    raw_result = result.raw_result

    assert isinstance(raw_result, dict)

    messages: object = raw_result["messages"]

    assert isinstance(messages, list)

    return messages


def test_graph_build_returns_compiled_graph(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证工作流返回不带 Checkpointer 的真实编译图。"""

    setup_logging("DEBUG")

    dependencies = make_dependencies([])
    second = make_dependencies([])

    assert dependencies.graph is not second.graph

    captured = capsys.readouterr()

    assert "Agent graph construction started" in captured.err
    assert "Agent graph compiled: nodes=2, fixed_edges=2, conditional_routes=2" in captured.err

    assert isinstance(dependencies.graph, CompiledStateGraph)
    assert dependencies.graph.checkpointer is None

    assert dependencies.model.calls == []
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []


def test_graph_build_has_expected_nodes() -> None:
    """验证编译图仅包含预期业务节点和框架边界节点。"""

    dependencies = make_dependencies([])

    drawable_graph = dependencies.graph.get_graph()

    assert set(drawable_graph.nodes) == {
        "__start__",
        "agent",
        "tools",
        "__end__",
    }


def test_graph_build_has_expected_edges() -> None:
    """验证固定边和条件边的数量、方向及条件属性。"""

    dependencies = make_dependencies([])

    drawable_graph = dependencies.graph.get_graph()

    actual_edges = {(edge.source, edge.target, edge.conditional) for edge in drawable_graph.edges}

    expected_edges = {
        ("__start__", "agent", False),
        ("tools", "agent", False),
        ("agent", "tools", True),
        ("agent", "__end__", True),
    }

    assert len(drawable_graph.edges) == 4
    assert actual_edges == expected_edges


def test_graph_direct_response() -> None:
    """验证模型直接回答时，工作流不经过工具节点并正常结束。"""

    response = make_final_response(content="READY")
    dependencies = make_dependencies([response])
    initial_state = make_initial_state()

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            initial_state,
        )
    )

    state = result.state

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []
    received = dependencies.model.calls[0]

    assert len(received) == 2
    assert received[0].content == TEST_PROMPT
    assert received[1].content == TEST_QUERY

    assert state["llm_calls"] == 1
    assert state["tool_calls"] == 0

    messages = state["messages"]

    assert len(messages) == 3

    final_message = messages[-1]

    assert isinstance(final_message, AIMessage)
    assert final_message.content == "READY"


def test_graph_direct_preserves_final_state() -> None:
    """验证直接回答路径保留最终正文、业务标识及输入状态。"""

    responses = [
        make_final_response(content="READY"),
        make_final_response(content=""),
        make_final_response(content="   "),
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "READY",
                }
            ]
        ),
    ]

    for response in responses:
        dependencies = make_dependencies([response])
        initial_state = make_initial_state()

        initial_snapshot = snapshot_state(initial_state)
        expected_content = deepcopy(response.content)
        expected_content_type = type(response.content)

        result = asyncio.run(
            run_graph(
                dependencies.graph,
                initial_state,
            )
        )

        state = result.state

        assert len(dependencies.model.calls) == 1
        assert dependencies.executor.attempts == []
        assert dependencies.executor.results == []

        assert state["llm_calls"] == 1
        assert state["tool_calls"] == 0

        assert state["session_id"] == initial_snapshot["session_id"]
        assert state["request_id"] == initial_snapshot["request_id"]
        assert state["user_id"] == initial_snapshot["user_id"]

        messages = state["messages"]

        assert len(messages) == 3

        final_message = messages[-1]

        assert isinstance(final_message, AIMessage)
        assert final_message.content == expected_content
        assert type(final_message.content) is expected_content_type

        assert snapshot_state(initial_state) == initial_snapshot


def test_graph_tool_call_completes_loop() -> None:
    """验证工作流完成模型调用、工具执行及最终回答的完整循环。"""

    tool_response = make_tool_response()
    final_response = make_final_response()

    dependencies = make_dependencies([tool_response, final_response])
    initial_state = make_initial_state()

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            initial_state,
        )
    )

    state = result.state

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    assert state["llm_calls"] == 2
    assert state["tool_calls"] == 1

    messages = state["messages"]

    assert len(messages) == 5

    tool_request = messages[2]
    tool_message = messages[3]
    final_message = messages[4]

    assert isinstance(tool_request, AIMessage)
    assert len(tool_request.tool_calls) == 1

    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "579"

    assert isinstance(final_message, AIMessage)
    assert final_message.content == "579"

    first_model_input = dependencies.model.calls[0]
    second_model_input = dependencies.model.calls[1]

    assert len(first_model_input) == 2
    assert len(second_model_input) == 4

    received_tool_message = second_model_input[-1]

    assert isinstance(received_tool_message, ToolMessage)
    assert received_tool_message.content == "579"


def test_graph_tool_call_executes_once() -> None:
    """验证合法工具请求仅执行一次，并产生正确的工具结果。"""

    expected_call = make_tool_call(f"{TEST_CALL_ID}-0")

    dependencies = make_dependencies(
        [
            make_tool_response(),
            make_final_response(),
        ]
    )
    initial_state = make_initial_state()

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            initial_state,
        )
    )

    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    actual_call = dependencies.executor.attempts[0]

    assert actual_call == expected_call

    tool_result = dependencies.executor.results[0]

    assert tool_result.name == "add_numbers"
    assert tool_result.tool_call_id == f"{TEST_CALL_ID}-0"
    assert tool_result.content == "579"

    assert result.state["tool_calls"] == 1

    tool_messages = [
        message for message in result.state["messages"] if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    assert tool_messages[0].content == "579"


def test_graph_tool_call_preserves_final_state() -> None:
    """验证工具循环完成后保留业务标识、最终回答及初始状态。"""

    final_response = make_final_response()

    dependencies = make_dependencies(
        [
            make_tool_response(),
            final_response,
        ]
    )

    initial_state = make_initial_state(
        session_id="tool_session_001",
        request_id="tool_request_001",
        user_id="tool_user_001",
    )

    initial_snapshot = snapshot_state(initial_state)
    expected_content = deepcopy(final_response.content)

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            initial_state,
        )
    )

    state = result.state

    assert state["session_id"] == initial_snapshot["session_id"]
    assert state["request_id"] == initial_snapshot["request_id"]
    assert state["user_id"] == initial_snapshot["user_id"]

    assert state["llm_calls"] == 2
    assert state["tool_calls"] == 1

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    messages = state["messages"]

    assert len(messages) == 5

    final_message = messages[-1]

    assert isinstance(final_message, AIMessage)
    assert final_message.content == expected_content

    assert final_message.tool_calls == []
    assert final_message.invalid_tool_calls == []

    assert snapshot_state(initial_state) == initial_snapshot


def test_graph_tool_call_stops_after_final_response() -> None:
    """验证最终回答出现后工作流立即结束，不继续调用模型或工具。"""

    dependencies = make_dependencies(
        [
            make_tool_response(),
            make_final_response(content="FINAL_ANSWER"),
        ]
    )

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            make_initial_state(),
        )
    )

    state = result.state

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    assert state["llm_calls"] == 2
    assert state["tool_calls"] == 1

    messages = state["messages"]

    assert len(messages) == 5

    final_message = messages[-1]

    assert isinstance(final_message, AIMessage)
    assert final_message.content == "FINAL_ANSWER"
    assert final_message.tool_calls == []
    assert final_message.invalid_tool_calls == []


def test_graph_messages_preserve_order() -> None:
    """验证工具循环中的消息顺序及原始消息对象身份。"""

    tool_response = make_tool_response()
    final_response = make_final_response()

    dependencies = make_dependencies([tool_response, final_response])
    initial_state = make_initial_state()

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            initial_state,
        )
    )

    messages = result.state["messages"]

    assert len(messages) == 5

    assert [type(message) for message in messages] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.results) == 1

    first_model_input = dependencies.model.calls[0]
    second_model_input = dependencies.model.calls[1]

    assert len(first_model_input) == 2
    assert len(second_model_input) == 4

    expected_messages = [
        first_model_input[0],
        first_model_input[1],
        tool_response,
        dependencies.executor.results[0],
        final_response,
    ]

    raw_messages = get_raw_messages(result)

    assert isinstance(raw_messages, list)
    assert len(raw_messages) == 5

    for index, expected_message in enumerate(expected_messages):
        assert raw_messages[index] is expected_message
        assert messages[index] is expected_message

    for index, model_message in enumerate(second_model_input):
        assert model_message is expected_messages[index]

    assert messages[0].content == TEST_PROMPT
    assert messages[1].content == TEST_QUERY
    assert messages[3].content == "579"
    assert messages[4].content == "579"


def test_graph_messages_preserve_call_ids() -> None:
    """验证工具调用 ID 在模型、执行器和消息状态之间完整传递。"""

    call_id = "gm02-tool-call-id"

    expected_call = make_tool_call(call_id)

    tool_response = AIMessage(
        id="gm02-request-message-id",
        content="",
        tool_calls=[make_tool_call(call_id)],
    )

    final_response = AIMessage(
        id="gm02-final-message-id",
        content="579",
    )

    dependencies = make_dependencies([tool_response, final_response])

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            make_initial_state(),
        )
    )

    messages = result.state["messages"]

    assert len(messages) == 5
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1
    assert len(dependencies.model.calls) == 2

    request_message = messages[2]
    tool_message = messages[3]
    final_message = messages[4]

    assert isinstance(request_message, AIMessage)
    assert isinstance(tool_message, ToolMessage)
    assert isinstance(final_message, AIMessage)

    assert request_message.id == "gm02-request-message-id"
    assert request_message.tool_calls == [expected_call]

    actual_call = dependencies.executor.attempts[0]

    assert actual_call == expected_call
    assert actual_call["id"] == call_id

    executor_result = dependencies.executor.results[0]

    assert executor_result.tool_call_id == call_id
    assert tool_message.tool_call_id == call_id
    assert tool_message.name == "add_numbers"
    assert tool_message.content == "579"

    second_model_input = dependencies.model.calls[1]

    assert len(second_model_input) == 4

    received_request = second_model_input[2]
    received_result = second_model_input[3]

    assert isinstance(received_request, AIMessage)
    assert isinstance(received_result, ToolMessage)

    assert received_request.tool_calls == [expected_call]
    assert received_result.tool_call_id == call_id

    assert final_message.id == "gm02-final-message-id"
    assert final_message.tool_calls == []
    assert final_message.invalid_tool_calls == []


def test_graph_messages_preserve_metadata() -> None:
    """验证两轮模型响应的完整消息元数据得到保留。"""

    tool_response = AIMessage(
        id="gm03-tool-request-message",
        content="",
        tool_calls=[
            make_tool_call("gm03-tool-call-id"),
        ],
        additional_kwargs={
            "trace_marker": "gm03-first-response",
        },
        response_metadata={
            "model_name": "offline-test-model",
            "finish_reason": "tool_calls",
        },
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
    )

    final_response = AIMessage(
        id="gm03-final-response-message",
        content="579",
        additional_kwargs={
            "trace_marker": "gm03-second-response",
        },
        response_metadata={
            "model_name": "offline-test-model",
            "finish_reason": "stop",
        },
        usage_metadata={
            "input_tokens": 40,
            "output_tokens": 5,
            "total_tokens": 45,
        },
    )

    expected_tool_response = deepcopy(tool_response.model_dump())
    expected_final_response = deepcopy(final_response.model_dump())

    dependencies = make_dependencies([tool_response, final_response])

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            make_initial_state(),
        )
    )

    messages = result.state["messages"]

    assert len(messages) == 5

    actual_tool_response = messages[2]
    actual_final_response = messages[4]

    assert isinstance(actual_tool_response, AIMessage)
    assert isinstance(actual_final_response, AIMessage)

    assert actual_tool_response.model_dump() == expected_tool_response

    assert actual_final_response.model_dump() == expected_final_response

    assert actual_tool_response.usage_metadata == {
        "input_tokens": 20,
        "output_tokens": 10,
        "total_tokens": 30,
    }

    assert actual_final_response.usage_metadata == {
        "input_tokens": 40,
        "output_tokens": 5,
        "total_tokens": 45,
    }

    assert len(dependencies.model.calls) == 2

    second_model_input = dependencies.model.calls[1]

    assert len(second_model_input) == 4

    received_tool_response = second_model_input[2]

    assert isinstance(received_tool_response, AIMessage)

    assert received_tool_response.model_dump() == expected_tool_response


def test_graph_isolation_between_sequential_runs() -> None:
    """验证复用同一编译图顺序运行时，各请求状态相互隔离。"""

    dependencies = make_dependencies(
        [
            make_tool_response(),
            make_final_response(content="SEQUENTIAL_A"),
            make_final_response(content="SEQUENTIAL_B"),
        ]
    )

    state_a = make_initial_state(
        session_id="sequential-session-a",
        request_id="sequential-request-a",
        user_id="sequential-user-a",
        query="SEQUENTIAL_QUERY_A",
    )

    state_b = make_initial_state(
        session_id="sequential-session-b",
        request_id="sequential-request-b",
        user_id="sequential-user-b",
        query="SEQUENTIAL_QUERY_B",
    )

    snapshot_a = snapshot_state(state_a)
    snapshot_b = snapshot_state(state_b)

    async def execute_runs() -> None:
        result_a = await run_graph(
            dependencies.graph,
            state_a,
        )

        completed_a_snapshot = snapshot_state(result_a.state)

        result_b = await run_graph(
            dependencies.graph,
            state_b,
        )

        assert result_a.state["session_id"] == state_a["session_id"]
        assert result_a.state["request_id"] == state_a["request_id"]
        assert result_a.state["user_id"] == state_a["user_id"]

        assert result_b.state["session_id"] == state_b["session_id"]
        assert result_b.state["request_id"] == state_b["request_id"]
        assert result_b.state["user_id"] == state_b["user_id"]

        assert result_a.state["llm_calls"] == 2
        assert result_a.state["tool_calls"] == 1

        assert result_b.state["llm_calls"] == 1
        assert result_b.state["tool_calls"] == 0

        messages_a = result_a.state["messages"]
        messages_b = result_b.state["messages"]

        assert len(messages_a) == 5
        assert len(messages_b) == 3

        assert isinstance(messages_a[1], HumanMessage)
        assert isinstance(messages_b[1], HumanMessage)

        assert messages_a[1].content == "SEQUENTIAL_QUERY_A"
        assert messages_b[1].content == "SEQUENTIAL_QUERY_B"

        assert messages_a[-1].content == "SEQUENTIAL_A"
        assert messages_b[-1].content == "SEQUENTIAL_B"

        assert isinstance(messages_a[3], ToolMessage)

        assert not any(isinstance(message, ToolMessage) for message in messages_b)

        assert get_raw_messages(result_a) is not get_raw_messages(result_b)

        assert len(dependencies.model.calls) == 3
        assert len(dependencies.executor.attempts) == 1
        assert len(dependencies.executor.results) == 1

        third_model_input = dependencies.model.calls[2]

        assert len(third_model_input) == 2
        assert isinstance(third_model_input[1], HumanMessage)
        assert third_model_input[1].content == "SEQUENTIAL_QUERY_B"

        assert snapshot_state(result_a.state) == completed_a_snapshot
        assert snapshot_state(state_a) == snapshot_a
        assert snapshot_state(state_b) == snapshot_b

    asyncio.run(execute_runs())


def test_graph_isolation_between_concurrent_runs() -> None:
    """验证同一编译图并发执行不同请求时保持状态隔离。"""

    async def execute_runs() -> None:
        tool_query = "CONCURRENT_QUERY_A"
        direct_query = "CONCURRENT_QUERY_B"

        model = RequestAwareModel(
            tool_query=tool_query,
            direct_query=direct_query,
        )

        dependencies = make_dependencies(
            request_model=model,
        )

        state_a = make_initial_state(
            session_id="concurrent-session-a",
            request_id="concurrent-request-a",
            user_id="concurrent-user-a",
            query=tool_query,
        )

        state_b = make_initial_state(
            session_id="concurrent-session-b",
            request_id="concurrent-request-b",
            user_id="concurrent-user-b",
            query=direct_query,
        )

        snapshot_a = snapshot_state(state_a)
        snapshot_b = snapshot_state(state_b)

        result_a, result_b = await asyncio.wait_for(
            asyncio.gather(
                run_graph(
                    dependencies.graph,
                    state_a,
                ),
                run_graph(
                    dependencies.graph,
                    state_b,
                ),
            ),
            timeout=10.0,
        )

        # 验证两个请求确实发生首轮模型调用重叠。
        assert model.first_rounds_ready.is_set()

        assert model.first_round_entered == {
            tool_query,
            direct_query,
        }

        assert len(model.calls) == 3

        tool_model_calls = model.calls_by_query[tool_query]
        direct_model_calls = model.calls_by_query[direct_query]

        assert len(tool_model_calls) == 2
        assert len(direct_model_calls) == 1

        assert len(model.calls[0]) == 2
        assert len(model.calls[1]) == 2
        assert len(model.calls[2]) == 4

        # 验证请求 A 的业务标识及调用计数。
        assert result_a.state["session_id"] == state_a["session_id"]
        assert result_a.state["request_id"] == state_a["request_id"]
        assert result_a.state["user_id"] == state_a["user_id"]

        assert result_a.state["llm_calls"] == 2
        assert result_a.state["tool_calls"] == 1

        # 验证请求 B 的业务标识及调用计数。
        assert result_b.state["session_id"] == state_b["session_id"]
        assert result_b.state["request_id"] == state_b["request_id"]
        assert result_b.state["user_id"] == state_b["user_id"]

        assert result_b.state["llm_calls"] == 1
        assert result_b.state["tool_calls"] == 0

        # 验证最终消息隔离。
        messages_a = result_a.state["messages"]
        messages_b = result_b.state["messages"]

        assert len(messages_a) == 5
        assert len(messages_b) == 3

        assert isinstance(messages_a[1], HumanMessage)
        assert isinstance(messages_b[1], HumanMessage)

        assert messages_a[1].content == tool_query
        assert messages_b[1].content == direct_query

        final_a = messages_a[-1]
        final_b = messages_b[-1]

        assert isinstance(final_a, AIMessage)
        assert isinstance(final_b, AIMessage)

        assert final_a.content == "CONCURRENT_TOOL_ANSWER"
        assert final_b.content == "CONCURRENT_DIRECT_ANSWER"

        # 验证工具仅属于请求 A。
        tool_message = messages_a[3]

        assert isinstance(tool_message, ToolMessage)
        assert tool_message.content == "579"
        assert tool_message.tool_call_id == model.tool_call_id

        assert not any(isinstance(message, ToolMessage) for message in messages_b)

        assert len(dependencies.executor.attempts) == 1
        assert len(dependencies.executor.results) == 1

        assert dependencies.executor.attempts[0]["id"] == model.tool_call_id

        # 验证两个请求传给模型的消息不存在交叉。
        for model_input in tool_model_calls:
            assert isinstance(model_input[1], HumanMessage)
            assert model_input[1].content == tool_query

        for model_input in direct_model_calls:
            assert isinstance(model_input[1], HumanMessage)
            assert model_input[1].content == direct_query

        # 验证框架原始输出及输入状态保持独立。
        assert get_raw_messages(result_a) is not get_raw_messages(result_b)

        assert snapshot_state(state_a) == snapshot_a
        assert snapshot_state(state_b) == snapshot_b

    asyncio.run(execute_runs())


def test_graph_error_rejects_invalid_tool_calls() -> None:
    """验证非法工具请求在路由阶段被拒绝，且不会执行工具。"""

    for valid_count in (0, 1, 2):
        response = make_tool_response(
            valid_count=valid_count,
            invalid_count=1,
        )

        dependencies = make_dependencies([response])
        initial_state = make_initial_state()

        with pytest.raises(ToolError) as exc_info:
            asyncio.run(
                run_graph(
                    dependencies.graph,
                    initial_state,
                )
            )

        assert exc_info.value.code == "INVALID_TOOL_CALL"

        assert len(dependencies.model.calls) == 1
        assert dependencies.executor.attempts == []
        assert dependencies.executor.results == []


def test_graph_error_enforces_tool_strategy() -> None:
    """验证工作流拒绝多工具请求及超出工具调用次数限制的请求。"""

    # 场景一：首轮模型返回多个合法工具请求。
    dependencies = make_dependencies(
        [
            make_tool_response(valid_count=2),
        ]
    )

    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert exc_info.value.code == "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 场景二和三：工具执行完成后，模型再次请求工具。
    for valid_count in (1, 2):
        dependencies = make_dependencies(
            [
                make_tool_response(valid_count=1),
                make_tool_response(valid_count=valid_count),
            ]
        )

        with pytest.raises(ToolError) as exc_info:
            asyncio.run(
                run_graph(
                    dependencies.graph,
                    make_initial_state(),
                )
            )

        assert exc_info.value.code == "TOOL_CALL_LIMIT_EXCEEDED"

        assert len(dependencies.model.calls) == 2
        assert len(dependencies.executor.attempts) == 1
        assert len(dependencies.executor.results) == 1

        assert dependencies.executor.results[0].content == "579"

        second_model_input = dependencies.model.calls[1]

        assert len(second_model_input) == 4

        tool_message = second_model_input[-1]

        assert isinstance(tool_message, ToolMessage)
        assert tool_message.content == "579"


def test_graph_error_propagates_dependency_failure() -> None:
    """验证模型、工具、未知异常及取消异常的传播边界。"""

    # 场景一：已经属于项目异常体系的模型异常原样传播。
    original_llm_error = LLMError(
        message="模拟模型超时",
        code="LLM_TIMEOUT",
    )

    dependencies = make_dependencies([original_llm_error])

    with pytest.raises(LLMError) as llm_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert llm_exc_info.value is original_llm_error
    assert llm_exc_info.value.code == "LLM_TIMEOUT"

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 场景二：SDK 连接异常经真实 LLMClient 转换并保留 cause。
    request = httpx2.Request(
        "POST",
        "https://example.invalid/v1/chat/completions",
    )

    sdk_error = APIConnectionError(request=request)

    dependencies = make_dependencies([sdk_error])

    with pytest.raises(LLMError) as sdk_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert sdk_exc_info.value.code == "LLM_CONNECTION_ERROR"
    assert sdk_exc_info.value.__cause__ is sdk_error

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 场景三：真实工具注册器拒绝未注册工具。
    unknown_tool_call = make_tool_call(
        "gx03-unknown-tool-call",
        name="unregistered_test_tool",
    )

    unknown_tool_response = AIMessage(
        content="",
        tool_calls=[unknown_tool_call],
    )

    dependencies = make_dependencies([unknown_tool_response])

    with pytest.raises(ToolError) as tool_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert tool_exc_info.value.code == "TOOL_NOT_FOUND"

    assert len(dependencies.model.calls) == 1
    assert len(dependencies.executor.attempts) == 1
    assert dependencies.executor.results == []

    assert dependencies.executor.attempts[0] == unknown_tool_call

    # 场景四：真实工具参数校验失败，并保留原始异常。
    invalid_arguments_call = make_tool_call(
        "gx03-invalid-arguments-call",
    )

    invalid_arguments_call["args"] = {
        "a": "not-an-integer",
        "b": 456,
    }

    invalid_arguments_response = AIMessage(
        content="",
        tool_calls=[invalid_arguments_call],
    )

    dependencies = make_dependencies([invalid_arguments_response])

    with pytest.raises(ToolError) as arguments_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert arguments_exc_info.value.code == "INVALID_TOOL_ARGUMENTS"
    assert isinstance(
        arguments_exc_info.value.__cause__,
        ValidationError,
    )

    assert len(dependencies.model.calls) == 1
    assert len(dependencies.executor.attempts) == 1
    assert dependencies.executor.results == []

    assert dependencies.executor.attempts[0] == invalid_arguments_call

    # 场景五：未知运行时异常不能被转换为虚假的业务成功结果。
    unexpected_error = RuntimeError(
        "gx03-unexpected-model-error",
    )

    dependencies = make_dependencies([unexpected_error])

    with pytest.raises(RuntimeError) as runtime_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert runtime_exc_info.value is unexpected_error

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 场景六：节点取消异常按照 LangGraph 实际行为传播。
    cancellation = asyncio.CancelledError(
        "gx03-model-cancellation",
    )

    dependencies = make_dependencies([cancellation])

    with pytest.raises(NodeCancelledError) as cancelled_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    cause: BaseException | None = cancelled_exc_info.value.__cause__

    while cause is not None and cause is not cancellation:
        cause = cause.__cause__

    assert isinstance(cause, asyncio.CancelledError)
    assert cause is cancellation

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []

    # 场景七：工具成功后第二轮模型失败，异常原样传播。
    second_round_error = LLMError(
        message="模拟第二轮模型超时",
        code="LLM_TIMEOUT",
    )

    dependencies = make_dependencies(
        [
            make_tool_response(),
            second_round_error,
        ]
    )

    with pytest.raises(LLMError) as second_exc_info:
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
            )
        )

    assert second_exc_info.value is second_round_error
    assert second_exc_info.value.code == "LLM_TIMEOUT"

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1
    assert dependencies.executor.results[0].content == "579"


def test_graph_error_enforces_recursion_limit() -> None:
    """验证运行调用方传入的 LangGraph 递归限制实际生效。"""

    assert GRAPH_RECURSION_LIMIT == 8

    # 场景一：正常递归限制允许完整工具循环。
    dependencies = make_dependencies(
        [
            make_tool_response(),
            make_final_response(),
        ]
    )

    result = asyncio.run(
        run_graph(
            dependencies.graph,
            make_initial_state(),
            recursion_limit=GRAPH_RECURSION_LIMIT,
        )
    )

    assert result.state["llm_calls"] == 2
    assert result.state["tool_calls"] == 1

    assert len(result.state["messages"]) == 5
    assert result.state["messages"][-1].content == "579"

    assert len(dependencies.model.calls) == 2
    assert len(dependencies.executor.attempts) == 1
    assert len(dependencies.executor.results) == 1

    # 场景二：低递归限制阻止完整工具循环。
    dependencies = make_dependencies(
        [
            make_tool_response(),
            make_final_response(),
        ]
    )

    with pytest.raises(GraphRecursionError):
        asyncio.run(
            run_graph(
                dependencies.graph,
                make_initial_state(),
                recursion_limit=1,
            )
        )

    assert len(dependencies.model.calls) == 1
    assert dependencies.executor.attempts == []
    assert dependencies.executor.results == []
