"""Agent 模型节点与工具节点专项测试。"""

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolCall,
    ToolMessage,
)

from knowledge_base_agent.agent.nodes import AgentNodes
from knowledge_base_agent.agent.protocol import AgentContext
from knowledge_base_agent.agent.state import (
    AgentState,
    AgentStateUpdate,
    build_initial_state,
)
from knowledge_base_agent.core.exceptions import (
    AgentError,
    LLMError,
    ToolError,
)
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers

pytestmark = pytest.mark.usefixtures("restore_logger")

TEST_QUERY = "private-query-marker"
TEST_PROMPT = "private-system-prompt-marker"
TEST_CALL_ID = "private-call-id-marker"


def make_initial_state() -> AgentState:
    """构建合法且独立的初始状态。"""

    context = AgentContext(
        session_id="session_001",
        request_id="request_001",
        query=TEST_QUERY,
    )

    return build_initial_state(
        context,
        system_prompt=TEST_PROMPT,
    )


def make_tool_call(
    call_id: str = TEST_CALL_ID,
) -> ToolCall:
    """构造合法的单个工具请求。"""

    return {
        "name": "add_numbers",
        "args": {
            "a": 123,
            "b": 456,
        },
        "id": call_id,
        "type": "tool_call",
    }


def make_invalid_tool_call() -> InvalidToolCall:
    """构造包含非法参数原文的工具请求。"""

    return {
        "name": "add_numbers",
        "args": "private-invalid-json-marker",
        "id": "invalid-call-001",
        "error": "Invalid JSON",
        "type": "invalid_tool_call",
    }


def make_tool_call_response(
    count: int = 1,
    *,
    include_invalid: bool = False,
) -> AIMessage:
    """构造包含指定数量工具请求的模型响应。"""

    calls = [make_tool_call(f"{TEST_CALL_ID}-{index}") for index in range(count)]

    invalid_calls = [make_invalid_tool_call()] if include_invalid else []

    return AIMessage(
        content="",
        tool_calls=calls,
        invalid_tool_calls=invalid_calls,
    )


def make_tool_state(
    response: AIMessage | None = None,
    *,
    tool_calls: int = 0,
) -> AgentState:
    """构建已经完成第一次模型调用的状态。"""

    state = make_initial_state()

    if response is None:
        response = make_tool_call_response()

    state["messages"].append(response)
    state["llm_calls"] = 1
    state["tool_calls"] = tool_calls

    return state


def make_tool_message(
    call_id: str = f"{TEST_CALL_ID}-0",
) -> ToolMessage:
    """构造用于模拟 Executor 返回值的工具消息。"""

    return ToolMessage(
        content="579",
        name="add_numbers",
        tool_call_id=call_id,
    )


@dataclass
class NodeTestDependencies:
    """一次节点测试所使用的独立替身。"""

    nodes: AgentNodes
    client: Mock
    executor: Mock
    ainvoke: AsyncMock
    aexecute: AsyncMock


def make_dependencies(
    *,
    response: AIMessage | None = None,
    tool_message: ToolMessage | None = None,
) -> NodeTestDependencies:
    """创建模型、工具执行器替身以及真实 AgentNodes。"""

    client = Mock(spec=LLMClient)
    executor = Mock(spec=ToolExecutor)

    ainvoke = AsyncMock(
        return_value=(response if response is not None else AIMessage(content="READY")),
    )

    aexecute = AsyncMock(
        return_value=(tool_message if tool_message is not None else make_tool_message()),
    )

    client.ainvoke = ainvoke
    executor.aexecute = aexecute

    nodes = AgentNodes(
        cast(LLMClient, client),
        cast(ToolExecutor, executor),
    )

    return NodeTestDependencies(
        nodes=nodes,
        client=client,
        executor=executor,
        ainvoke=ainvoke,
        aexecute=aexecute,
    )


def assert_model_not_called(
    dependencies: NodeTestDependencies,
) -> None:
    """确认模型同步及异步入口均未被调用。"""

    dependencies.client.invoke.assert_not_called()
    dependencies.ainvoke.assert_not_called()
    dependencies.ainvoke.assert_not_awaited()


def assert_executor_not_called(
    dependencies: NodeTestDependencies,
) -> None:
    """确认工具执行器同步及异步入口均未被调用。"""

    dependencies.executor.execute.assert_not_called()
    dependencies.aexecute.assert_not_called()
    dependencies.aexecute.assert_not_awaited()


def assert_model_called_once(
    dependencies: NodeTestDependencies,
) -> None:
    """确认只有一次异步模型调用。"""

    dependencies.client.invoke.assert_not_called()
    dependencies.ainvoke.assert_called_once()
    dependencies.ainvoke.assert_awaited_once()


def assert_executor_called_once(
    dependencies: NodeTestDependencies,
) -> None:
    """确认只有一次异步工具执行。"""

    dependencies.executor.execute.assert_not_called()
    dependencies.aexecute.assert_called_once()
    dependencies.aexecute.assert_awaited_once()


def get_update_message(
    update: AgentStateUpdate,
) -> BaseMessage:
    """获取节点部分更新中唯一的新增消息。"""

    assert "messages" in update

    messages = update["messages"]

    assert len(messages) == 1

    return messages[0]


def get_model_input(
    mock: AsyncMock,
) -> list[BaseMessage]:
    """读取并校验模型替身收到的实际消息列表。"""

    call = mock.await_args

    assert call is not None
    assert len(call.args) == 1
    assert not call.kwargs

    value: object = call.args[0]

    assert isinstance(value, list)
    assert all(isinstance(message, BaseMessage) for message in value)

    return cast(list[BaseMessage], value)


def snapshot_state(
    state: AgentState,
) -> dict[str, object]:
    """保存状态快照及完整消息数据，用于检查原地修改。"""

    snapshot: dict[str, object] = dict(state)

    snapshot["messages"] = [message.model_dump() for message in state["messages"]]

    return deepcopy(snapshot)


def assert_agent_rejected(
    state: AgentState,
    *,
    expected_code: str = "INVALID_AGENT_STATE",
) -> None:
    """验证模型节点在调用依赖之前拒绝非法状态。"""

    dependencies = make_dependencies()

    before = deepcopy(state)

    with pytest.raises(AgentError) as exc_info:
        asyncio.run(dependencies.nodes.agent(state))

    assert exc_info.value.code == expected_code

    assert_model_not_called(dependencies)
    assert_executor_not_called(dependencies)

    assert state == before


def assert_tools_rejected(
    state: AgentState,
    *,
    expected_type: type[AgentError] | type[ToolError],
    expected_code: str,
) -> None:
    """验证工具节点在执行依赖之前拒绝非法状态。"""

    dependencies = make_dependencies()

    before = deepcopy(state)

    with pytest.raises(expected_type) as exc_info:
        asyncio.run(dependencies.nodes.tools(state))

    assert exc_info.value.code == expected_code

    assert_model_not_called(dependencies)
    assert_executor_not_called(dependencies)

    assert state == before


def test_agent_returns_direct_response() -> None:
    """AN01：首轮普通回答只调用一次模型。"""

    response = AIMessage(content="READY")

    dependencies = make_dependencies(
        response=response,
    )

    state = make_initial_state()
    before = snapshot_state(state)

    update = asyncio.run(dependencies.nodes.agent(state))

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)

    assert get_update_message(update) is response
    assert response.content == "READY"

    assert update["llm_calls"] == 1
    assert snapshot_state(state) == before


def test_agent_preserves_tool_call_response() -> None:
    """AN02：模型工具请求应原样返回，不在模型节点执行。"""

    response = make_tool_call_response()

    before_response = response.model_dump()

    dependencies = make_dependencies(
        response=response,
    )

    state = make_initial_state()
    before = snapshot_state(state)

    update = asyncio.run(dependencies.nodes.agent(state))

    message = get_update_message(update)

    assert isinstance(message, AIMessage)
    assert message is response
    assert message.content == ""

    assert len(message.tool_calls) == 1

    call = message.tool_calls[0]

    assert call["name"] == "add_numbers"

    assert call["args"] == {
        "a": 123,
        "b": 456,
    }

    assert call["id"] == f"{TEST_CALL_ID}-0"

    assert update["llm_calls"] == 1

    assert message.model_dump() == before_response
    assert snapshot_state(state) == before

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)


def test_agent_preserves_response_metadata() -> None:
    """AN03：完整保留模型消息及其元数据。"""

    response = AIMessage(
        content="metadata-response",
        id="response_001",
        additional_kwargs={
            "reasoning_content": "simulated reasoning",
        },
        response_metadata={
            "model_name": "simulated-model",
            "finish_reason": "stop",
        },
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )

    before_response = response.model_dump()

    dependencies = make_dependencies(
        response=response,
    )

    update = asyncio.run(dependencies.nodes.agent(make_initial_state()))

    message = get_update_message(update)

    assert isinstance(message, AIMessage)
    assert message is response

    assert message.id == "response_001"

    assert message.additional_kwargs == {
        "reasoning_content": "simulated reasoning",
    }

    assert message.response_metadata == {
        "model_name": "simulated-model",
        "finish_reason": "stop",
    }

    assert message.usage_metadata == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
    }

    assert message.model_dump() == before_response

    assert update["llm_calls"] == 1

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)


def test_agent_preserves_response_variants() -> None:
    """AN04：模型节点不提前判断工具策略或最终正文。"""

    responses = [
        AIMessage(content=""),
        AIMessage(content="   "),
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "structured response",
                }
            ],
        ),
        make_tool_call_response(
            count=0,
            include_invalid=True,
        ),
        make_tool_call_response(count=2),
    ]

    for response in responses:
        dependencies = make_dependencies(
            response=response,
        )

        state = make_initial_state()

        before_state = snapshot_state(state)
        before_response = response.model_dump()

        update = asyncio.run(dependencies.nodes.agent(state))

        message = get_update_message(update)

        assert message is response
        assert message.model_dump() == before_response

        assert update["llm_calls"] == 1

        assert_model_called_once(dependencies)
        assert_executor_not_called(dependencies)

        assert snapshot_state(state) == before_state


def test_agent_uses_message_list_snapshot() -> None:
    """AU01：每次调用传入独立列表，但保留消息对象身份。"""

    state = make_initial_state()
    before = snapshot_state(state)

    received: list[list[BaseMessage]] = []

    response = AIMessage(content="READY")

    async def fake_ainvoke(
        messages: list[BaseMessage],
    ) -> AIMessage:
        assert messages is not state["messages"]
        assert messages == state["messages"]

        assert all(
            actual is original
            for actual, original in zip(
                messages,
                state["messages"],
                strict=True,
            )
        )

        received.append(messages)

        messages.append(AIMessage(content="snapshot mutation"))

        return response

    dependencies = make_dependencies()
    dependencies.ainvoke.side_effect = fake_ainvoke

    first_update = asyncio.run(dependencies.nodes.agent(state))

    second_update = asyncio.run(dependencies.nodes.agent(state))

    assert len(received) == 2
    assert received[0] is not received[1]

    assert len(received[0]) == 3
    assert len(received[1]) == 3

    assert len(state["messages"]) == 2

    assert get_update_message(first_update) is response
    assert get_update_message(second_update) is response

    assert first_update["llm_calls"] == 1
    assert second_update["llm_calls"] == 1

    assert dependencies.ainvoke.call_count == 2
    assert dependencies.ainvoke.await_count == 2

    dependencies.client.invoke.assert_not_called()

    assert_executor_not_called(dependencies)

    assert snapshot_state(state) == before


def test_agent_returns_partial_update(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AU02：仅更新 messages 和 llm_calls，并检查日志。"""

    setup_logging("DEBUG")

    response = AIMessage(
        content="private-model-response-marker",
    )

    dependencies = make_dependencies(
        response=response,
    )

    state = make_initial_state()

    before = snapshot_state(state)
    original_messages = state["messages"]

    update = asyncio.run(dependencies.nodes.agent(state))

    assert set(update) == {
        "messages",
        "llm_calls",
    }

    assert update["llm_calls"] == 1
    assert get_update_message(update) is response

    assert state["messages"] is original_messages
    assert len(state["messages"]) == 2

    assert state["llm_calls"] == 0
    assert state["tool_calls"] == 0

    assert snapshot_state(state) == before

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)

    captured = capsys.readouterr()

    assert "knowledge_base_agent.agent.nodes" in captured.err

    assert "Agent node started: messages=2, llm_calls=0" in captured.err

    assert "Agent node completed: llm_calls=1" in captured.err

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err

    assert "private-model-response-marker" not in captured.err


def test_agent_second_call_uses_updated_history() -> None:
    """AU03：第二轮模型调用使用完整工具请求及结果。"""

    state = make_tool_state()

    tool_message = make_tool_message()

    state["messages"].append(tool_message)
    state["tool_calls"] = 1

    before = snapshot_state(state)

    response = AIMessage(content="579")

    dependencies = make_dependencies(
        response=response,
    )

    update = asyncio.run(dependencies.nodes.agent(state))

    passed_messages = get_model_input(dependencies.ainvoke)

    assert len(passed_messages) == 4
    assert passed_messages == state["messages"]

    assert passed_messages is not state["messages"]

    assert isinstance(passed_messages[0], SystemMessage)
    assert isinstance(passed_messages[1], HumanMessage)

    request = passed_messages[2]
    result = passed_messages[3]

    assert isinstance(request, AIMessage)
    assert isinstance(result, ToolMessage)

    assert len(request.tool_calls) == 1

    assert request.tool_calls[0]["id"] == result.tool_call_id

    assert result.content == "579"
    assert result is tool_message

    assert set(update) == {
        "messages",
        "llm_calls",
    }

    assert update["llm_calls"] == 2

    assert get_update_message(update) is response

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)

    assert snapshot_state(state) == before


def test_agent_rejects_empty_messages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AV01：空消息状态必须在模型调用之前被拒绝。"""

    setup_logging("DEBUG")

    state = make_initial_state()

    state["messages"] = []

    assert_agent_rejected(state)

    captured = capsys.readouterr()

    assert "Node rejected state: node=agent, code=INVALID_AGENT_STATE" in captured.err

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err


def test_agent_rejects_invalid_messages() -> None:
    """AV02：拒绝缺失或类型不合法的消息字段。"""

    missing: dict[str, object] = dict(make_initial_state())

    del missing["messages"]

    assert_agent_rejected(cast(AgentState, missing))

    invalid_values: list[object] = [
        None,
        "invalid",
        {"content": "invalid"},
        (HumanMessage(content="tuple"),),
        [
            HumanMessage(content="valid"),
            "invalid-element",
        ],
    ]

    for value in invalid_values:
        malformed: dict[str, object] = dict(make_initial_state())

        malformed["messages"] = value

        assert_agent_rejected(cast(AgentState, malformed))


def test_agent_rejects_invalid_llm_counter() -> None:
    """AV03：模型计数器必须为严格的非负整数。"""

    missing: dict[str, object] = dict(make_initial_state())

    del missing["llm_calls"]

    assert_agent_rejected(cast(AgentState, missing))

    invalid_values: list[object] = [
        -1,
        True,
        False,
        1.0,
        "1",
        None,
    ]

    for value in invalid_values:
        malformed: dict[str, object] = dict(make_initial_state())

        malformed["llm_calls"] = value

        assert_agent_rejected(cast(AgentState, malformed))


def test_agent_rejects_llm_call_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AV04：禁止第三次及更多模型调用。"""

    setup_logging("DEBUG")

    for current_calls in (2, 3):
        state = make_initial_state()

        state["llm_calls"] = current_calls

        assert_agent_rejected(
            state,
            expected_code=("AGENT_LLM_CALL_LIMIT_EXCEEDED"),
        )

        assert state["llm_calls"] == current_calls

    captured = capsys.readouterr()

    assert (
        captured.err.count("Node rejected state: node=agent, code=AGENT_LLM_CALL_LIMIT_EXCEEDED")
        == 2
    )

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err


def test_agent_propagates_llm_error() -> None:
    """AX01：保留模型异常对象及其异常链。"""

    dependencies = make_dependencies()

    original_cause = TimeoutError("simulated timeout")

    original_error = LLMError(
        message="模型调用超时",
        code="LLM_TIMEOUT",
    )

    original_error.__cause__ = original_cause

    dependencies.ainvoke.side_effect = original_error

    state = make_initial_state()
    before = snapshot_state(state)

    with pytest.raises(LLMError) as exc_info:
        asyncio.run(dependencies.nodes.agent(state))

    assert exc_info.value is original_error

    assert exc_info.value.code == "LLM_TIMEOUT"

    assert exc_info.value.__cause__ is original_cause

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)

    assert state["llm_calls"] == 0
    assert snapshot_state(state) == before


def test_agent_propagates_unexpected_error() -> None:
    """AX02：未知错误不能被吞掉或重新包装。"""

    errors = [
        RuntimeError("unexpected runtime error"),
        TypeError("unexpected type error"),
    ]

    for original_error in errors:
        dependencies = make_dependencies()

        dependencies.ainvoke.side_effect = original_error

        state = make_initial_state()
        before = snapshot_state(state)

        with pytest.raises(type(original_error)) as exc_info:
            asyncio.run(dependencies.nodes.agent(state))

        assert exc_info.value is original_error

        assert_model_called_once(dependencies)
        assert_executor_not_called(dependencies)

        assert state["llm_calls"] == 0
        assert snapshot_state(state) == before


def test_agent_propagates_cancellation() -> None:
    """AX03：模型请求取消后不生成成功状态更新。"""

    dependencies = make_dependencies()

    cancellation = asyncio.CancelledError("simulated cancellation")

    dependencies.ainvoke.side_effect = cancellation

    state = make_initial_state()
    before = snapshot_state(state)

    async def verify() -> None:
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await dependencies.nodes.agent(state)

        assert exc_info.value is cancellation

    asyncio.run(verify())

    assert_model_called_once(dependencies)
    assert_executor_not_called(dependencies)

    assert state["llm_calls"] == 0
    assert snapshot_state(state) == before


def test_tools_executes_single_tool_call() -> None:
    """TN01：工具节点只执行唯一的原始工具请求。"""

    response = make_tool_call_response()

    expected_call = response.tool_calls[0]

    tool_message = make_tool_message()

    dependencies = make_dependencies(
        tool_message=tool_message,
    )

    state = make_tool_state(response)
    before = snapshot_state(state)

    update = asyncio.run(dependencies.nodes.tools(state))

    assert_executor_called_once(dependencies)
    assert_model_not_called(dependencies)

    dependencies.aexecute.assert_awaited_once_with(expected_call)

    await_args = dependencies.aexecute.await_args

    assert await_args is not None
    assert len(await_args.args) == 1
    assert not await_args.kwargs

    assert await_args.args[0] is expected_call

    message = get_update_message(update)

    assert isinstance(message, ToolMessage)

    assert message is tool_message
    assert message.content == "579"
    assert message.name == "add_numbers"

    assert message.tool_call_id == expected_call["id"]

    assert update["tool_calls"] == 1

    assert snapshot_state(state) == before


def test_tools_preserves_tool_message_and_update(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TN02：保留完整工具消息，只返回工具相关状态更新。"""

    setup_logging("DEBUG")

    response = make_tool_call_response()

    tool_message = ToolMessage(
        content="private-tool-result-marker",
        name="add_numbers",
        id="tool_message_001",
        tool_call_id=f"{TEST_CALL_ID}-0",
        additional_kwargs={
            "extra": "private-tool-metadata-marker",
        },
        response_metadata={
            "source": "simulated-executor",
        },
        artifact={
            "raw_result": "private-artifact-marker",
        },
    )

    before_tool = tool_message.model_dump()

    dependencies = make_dependencies(
        tool_message=tool_message,
    )

    state = make_tool_state(response)

    before = snapshot_state(state)
    original_messages = state["messages"]

    update = asyncio.run(dependencies.nodes.tools(state))

    assert set(update) == {
        "messages",
        "tool_calls",
    }

    message = get_update_message(update)

    assert isinstance(message, ToolMessage)
    assert message is tool_message

    assert message.id == "tool_message_001"
    assert message.name == "add_numbers"

    assert message.tool_call_id == f"{TEST_CALL_ID}-0"

    assert message.model_dump() == before_tool

    assert message.artifact == {
        "raw_result": "private-artifact-marker",
    }

    assert update["tool_calls"] == 1

    assert state["messages"] is original_messages
    assert len(state["messages"]) == 3

    assert state["llm_calls"] == 1
    assert state["tool_calls"] == 0

    assert snapshot_state(state) == before

    assert_executor_called_once(dependencies)
    assert_model_not_called(dependencies)

    captured = capsys.readouterr()

    assert "knowledge_base_agent.agent.nodes" in captured.err

    assert "Tools node started: messages=3, tool_calls=0" in captured.err

    assert "Tools node completed: tool_calls=1" in captured.err

    forbidden_values = (
        TEST_QUERY,
        TEST_PROMPT,
        TEST_CALL_ID,
        "private-tool-result-marker",
        "private-tool-metadata-marker",
        "private-artifact-marker",
        "123",
        "456",
    )

    for value in forbidden_values:
        assert value not in captured.err


def test_tools_with_real_executor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TN03：使用真实工具组件执行 add_numbers。"""

    setup_logging("DEBUG")

    dependencies = make_dependencies()

    registry = ToolRegistry()
    registry.register(add_numbers)

    executor = ToolExecutor(registry)

    nodes = AgentNodes(
        cast(LLMClient, dependencies.client),
        executor,
    )

    response = make_tool_call_response()

    state = make_tool_state(response)
    before = snapshot_state(state)

    update = asyncio.run(nodes.tools(state))

    message = get_update_message(update)

    assert isinstance(message, ToolMessage)

    assert message.content == "579"
    assert message.name == "add_numbers"

    assert message.tool_call_id == response.tool_calls[0]["id"]

    assert update["tool_calls"] == 1

    assert state["tool_calls"] == 0
    assert snapshot_state(state) == before

    assert_model_not_called(dependencies)

    assert registry.get("add_numbers") is add_numbers

    captured = capsys.readouterr()

    assert "knowledge_base_agent.tools.executor" in captured.err

    assert captured.err.count("Tool execution completed: name=add_numbers") == 1


def test_tools_rejects_invalid_state() -> None:
    """TV01：拒绝非法消息状态、最后消息类型及计数器。"""

    invalid_states: list[dict[str, object]] = []

    # 第一类：messages 字段缺失。
    missing_messages: dict[str, object] = dict(make_tool_state())

    del missing_messages["messages"]

    invalid_states.append(missing_messages)

    # 第二类：messages 字段值不合法。
    invalid_message_values: list[object] = [
        None,
        [],
        "invalid",
        {"content": "invalid"},
        (HumanMessage(content="tuple"),),
        [
            HumanMessage(content="valid"),
            "invalid-element",
        ],
    ]

    for value in invalid_message_values:
        malformed: dict[str, object] = dict(make_tool_state())

        malformed["messages"] = value

        invalid_states.append(malformed)

    # 第三类：最后一条消息不是 AIMessage。
    invalid_last_messages: list[BaseMessage] = [
        HumanMessage(content="human"),
        SystemMessage(content="system"),
        make_tool_message(),
    ]

    for message in invalid_last_messages:
        wrong_last = make_tool_state()

        wrong_last["messages"].append(message)

        invalid_states.append(dict(wrong_last))

    # 第四类：tool_calls 字段缺失。
    missing_counter: dict[str, object] = dict(make_tool_state())

    del missing_counter["tool_calls"]

    invalid_states.append(missing_counter)

    # 第五类：tool_calls 字段值不合法。
    invalid_counter_values: list[object] = [
        -1,
        True,
        False,
        1.0,
        "1",
        None,
    ]

    for value in invalid_counter_values:
        malformed_counter: dict[str, object] = dict(make_tool_state())

        malformed_counter["tool_calls"] = value

        invalid_states.append(malformed_counter)

    for malformed_state in invalid_states:
        assert_tools_rejected(
            cast(AgentState, malformed_state),
            expected_type=AgentError,
            expected_code="INVALID_AGENT_STATE",
        )


def test_tools_rejects_invalid_tool_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TV02：非法工具请求优先于工具次数和数量检查。"""

    setup_logging("DEBUG")

    cases = [
        (0, 0),
        (1, 0),
        (2, 0),
        (1, 1),
    ]

    for valid_count, executed_count in cases:
        response = make_tool_call_response(
            count=valid_count,
            include_invalid=True,
        )

        state = make_tool_state(
            response,
            tool_calls=executed_count,
        )

        assert_tools_rejected(
            state,
            expected_type=ToolError,
            expected_code="INVALID_TOOL_CALL",
        )

    captured = capsys.readouterr()

    assert captured.err.count(
        "Node rejected tool request: node=tools, code=INVALID_TOOL_CALL"
    ) == len(cases)

    assert "private-invalid-json-marker" not in captured.err

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err
    assert TEST_CALL_ID not in captured.err


def test_tools_rejects_invalid_tool_call_count() -> None:
    """TV03：工具节点必须收到恰好一个合法工具请求。"""

    zero_response = make_tool_call_response(
        count=0,
    )

    zero_state = make_tool_state(
        zero_response,
    )

    assert_tools_rejected(
        zero_state,
        expected_type=AgentError,
        expected_code="INVALID_AGENT_STATE",
    )

    for count in (2, 3):
        response = make_tool_call_response(
            count=count,
        )

        state = make_tool_state(response)

        assert_tools_rejected(
            state,
            expected_type=ToolError,
            expected_code=("MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"),
        )


def test_tools_rejects_tool_call_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TV04：工具次数限制优先于合法请求数量判断。"""

    setup_logging("DEBUG")

    cases = [
        (1, 1),
        (1, 2),
        (2, 1),
        (1, 0),
    ]

    for executed_count, valid_count in cases:
        response = make_tool_call_response(
            count=valid_count,
        )

        state = make_tool_state(
            response,
            tool_calls=executed_count,
        )

        assert_tools_rejected(
            state,
            expected_type=ToolError,
            expected_code="TOOL_CALL_LIMIT_EXCEEDED",
        )

        assert state["tool_calls"] == executed_count

    # 非法工具请求仍然具有更高优先级。
    invalid_response = make_tool_call_response(
        count=1,
        include_invalid=True,
    )

    invalid_state = make_tool_state(
        invalid_response,
        tool_calls=1,
    )

    assert_tools_rejected(
        invalid_state,
        expected_type=ToolError,
        expected_code="INVALID_TOOL_CALL",
    )

    captured = capsys.readouterr()

    assert captured.err.count(
        "Node rejected tool request: node=tools, code=TOOL_CALL_LIMIT_EXCEEDED"
    ) == len(cases)

    assert captured.err.count("Node rejected tool request: node=tools, code=INVALID_TOOL_CALL") == 1

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err
    assert TEST_CALL_ID not in captured.err

    assert "private-invalid-json-marker" not in captured.err


def test_tools_propagates_tool_error() -> None:
    """TX01：保留 Executor 的业务异常、code 及异常链。"""

    error_codes = (
        "TOOL_NOT_FOUND",
        "INVALID_TOOL_ARGUMENTS",
        "TOOL_EXECUTION_ERROR",
    )

    for code in error_codes:
        dependencies = make_dependencies()

        original_cause = ValueError("simulated tool failure")

        original_error = ToolError(
            message="工具执行失败",
            code=code,
        )

        original_error.__cause__ = original_cause

        dependencies.aexecute.side_effect = original_error

        state = make_tool_state()
        before = snapshot_state(state)

        with pytest.raises(ToolError) as exc_info:
            asyncio.run(dependencies.nodes.tools(state))

        assert exc_info.value is original_error
        assert exc_info.value.code == code

        assert exc_info.value.__cause__ is original_cause

        assert_executor_called_once(dependencies)
        assert_model_not_called(dependencies)

        assert state["tool_calls"] == 0
        assert snapshot_state(state) == before


def test_tools_propagates_unexpected_error() -> None:
    """TX02：未知工具异常保持原类型和对象身份。"""

    errors = [
        RuntimeError("unexpected runtime error"),
        TypeError("unexpected type error"),
    ]

    for original_error in errors:
        dependencies = make_dependencies()

        dependencies.aexecute.side_effect = original_error

        state = make_tool_state()
        before = snapshot_state(state)

        with pytest.raises(type(original_error)) as exc_info:
            asyncio.run(dependencies.nodes.tools(state))

        assert exc_info.value is original_error

        assert_executor_called_once(dependencies)
        assert_model_not_called(dependencies)

        assert state["tool_calls"] == 0
        assert snapshot_state(state) == before


def test_tools_propagates_cancellation() -> None:
    """TX03：工具调用取消后不生成成功更新。"""

    dependencies = make_dependencies()

    cancellation = asyncio.CancelledError("simulated tool cancellation")

    dependencies.aexecute.side_effect = cancellation

    state = make_tool_state()
    before = snapshot_state(state)

    async def verify() -> None:
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await dependencies.nodes.tools(state)

        assert exc_info.value is cancellation

    asyncio.run(verify())

    assert_executor_called_once(dependencies)
    assert_model_not_called(dependencies)

    assert state["tool_calls"] == 0
    assert snapshot_state(state) == before
