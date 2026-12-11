"""Agent 条件路由、策略优先级与状态不变性测试。"""

from copy import deepcopy
from typing import Literal, cast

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

from knowledge_base_agent.agent.protocol import AgentContext
from knowledge_base_agent.agent.routing import route_after_agent
from knowledge_base_agent.agent.state import (
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    AgentState,
    build_initial_state,
)
from knowledge_base_agent.core.exceptions import (
    AgentError,
    ToolError,
)
from knowledge_base_agent.core.logging import setup_logging

pytestmark = pytest.mark.usefixtures("restore_logger")

TEST_QUERY = "private-routing-query-marker"
TEST_PROMPT = "private-routing-prompt-marker"
TEST_CALL_ID = "private-routing-call-id-marker"
INVALID_JSON_MARKER = "private-routing-invalid-json-marker"


def make_initial_state() -> AgentState:
    """创建独立的合法初始状态。"""

    return build_initial_state(
        AgentContext(
            session_id="session_001",
            request_id="request_001",
            query=TEST_QUERY,
        ),
        system_prompt=TEST_PROMPT,
    )


def make_tool_call(
    call_id: str,
    *,
    name: str = "add_numbers",
) -> ToolCall:
    """创建固定的合法工具请求。"""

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
    """创建用于验证非法请求优先级的数据。"""

    return {
        "name": "add_numbers",
        "args": INVALID_JSON_MARKER,
        "id": call_id,
        "error": "Invalid JSON",
        "type": "invalid_tool_call",
    }


def make_ai_response(
    valid_count: int = 0,
    *,
    invalid_count: int = 0,
    content: str = "",
) -> AIMessage:
    """创建包含指定工具请求数量的模型响应。"""

    valid_calls = [make_tool_call(f"{TEST_CALL_ID}-{index}") for index in range(valid_count)]

    invalid_calls = [
        make_invalid_tool_call(f"invalid-call-{index}") for index in range(invalid_count)
    ]

    return AIMessage(
        content=content,
        tool_calls=valid_calls,
        invalid_tool_calls=invalid_calls,
    )


def make_routing_state(
    response: AIMessage,
    *,
    llm_calls: int = 1,
    tool_calls: int = 0,
) -> AgentState:
    """构造用于路由测试的状态。"""

    state = make_initial_state()

    state["messages"].append(response)

    state["llm_calls"] = llm_calls
    state["tool_calls"] = tool_calls

    return state


def make_second_round_state(
    response: AIMessage,
) -> AgentState:
    """构造包含完整工具执行历史的第二轮状态。"""

    state = make_initial_state()

    first_response = AIMessage(
        content="",
        tool_calls=[
            make_tool_call("first-round-call"),
        ],
    )

    tool_message = ToolMessage(
        content="579",
        name="add_numbers",
        tool_call_id="first-round-call",
    )

    state["messages"].extend(
        [
            first_response,
            tool_message,
            response,
        ],
    )

    state["llm_calls"] = 2
    state["tool_calls"] = 1

    return state


def snapshot_state(
    state: AgentState,
) -> dict[str, object]:
    """保存完整状态及消息数据快照。"""

    snapshot: dict[str, object] = dict(state)

    snapshot["messages"] = [message.model_dump() for message in state["messages"]]

    return deepcopy(snapshot)


def assert_route_success(
    state: AgentState,
    expected_route: Literal["tools", "end"],
) -> None:
    """验证正常路由结果及状态不变性。"""

    before = snapshot_state(state)

    result = route_after_agent(state)

    assert isinstance(result, str)
    assert result == expected_route

    assert snapshot_state(state) == before


def assert_route_error(
    state: AgentState,
    *,
    expected_type: type[AgentError] | type[ToolError],
    expected_code: str,
) -> None:
    """验证路由异常类型、错误标识与状态不变性。"""

    before = deepcopy(state)

    with pytest.raises(expected_type) as exc_info:
        route_after_agent(state)

    assert type(exc_info.value) is expected_type
    assert exc_info.value.code == expected_code

    assert state == before


def test_route_direct_first_response(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RD01：首轮普通回答应直接结束。"""

    setup_logging("DEBUG")

    response = AIMessage(
        content="private-routing-response-marker",
    )

    state = make_routing_state(response)

    assert state["llm_calls"] == 1
    assert state["tool_calls"] == 0

    assert_route_success(state, "end")

    assert state["messages"][-1] is response

    assert response.content == "private-routing-response-marker"

    captured = capsys.readouterr()

    assert "knowledge_base_agent.agent.routing" in captured.err

    assert (
        "Agent routing started: llm_calls=1, "
        "tool_calls=0, valid_calls=0, invalid_calls=0" in captured.err
    )

    assert "Agent routing completed: route=end" in captured.err

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err

    assert "private-routing-response-marker" not in captured.err


def test_route_final_after_tool_execution() -> None:
    """RD02：工具执行完成后允许正常结束。"""

    final_response = AIMessage(content="579")

    state = make_second_round_state(
        final_response,
    )

    before = snapshot_state(state)

    assert state["llm_calls"] == 2
    assert state["tool_calls"] == 1

    assert len(state["messages"]) == 5

    first_response = state["messages"][2]
    tool_message = state["messages"][3]

    assert isinstance(first_response, AIMessage)
    assert isinstance(tool_message, ToolMessage)

    assert len(first_response.tool_calls) == 1

    assert first_response.tool_calls[0]["id"] == tool_message.tool_call_id

    assert_route_success(state, "end")

    assert state["messages"][-1] is final_response

    assert final_response.tool_calls == []

    assert tool_message.content == "579"

    assert tool_message.tool_call_id == "first-round-call"

    assert snapshot_state(state) == before


def test_route_direct_response_variants() -> None:
    """RD03：路由不提前校验最终回答正文。"""

    responses = [
        AIMessage(content="READY"),
        AIMessage(content=""),
        AIMessage(content="   "),
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "structured response",
                },
            ],
        ),
    ]

    for response in responses:
        state = make_routing_state(response)

        before_response = deepcopy(response.model_dump())

        assert_route_success(state, "end")

        assert state["messages"][-1] is response

        assert response.model_dump() == before_response


def test_route_single_tool_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT01：唯一合法工具请求应进入 tools。"""

    setup_logging("DEBUG")

    response = make_ai_response(
        valid_count=1,
    )

    state = make_routing_state(response)

    original_call = response.tool_calls[0]

    before_call = deepcopy(original_call)

    assert response.content == ""

    assert_route_success(state, "tools")

    assert state["tool_calls"] == 0

    assert state["llm_calls"] == 1

    assert len(state["messages"]) == 3

    assert state["messages"][-1] is response

    assert response.tool_calls[0] is original_call

    assert response.tool_calls[0] == before_call

    assert original_call["name"] == "add_numbers"

    assert original_call["args"] == {
        "a": 123,
        "b": 456,
    }

    assert original_call["id"] == f"{TEST_CALL_ID}-0"

    captured = capsys.readouterr()

    assert "Agent routing completed: route=tools" in captured.err

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err
    assert TEST_CALL_ID not in captured.err


def test_route_single_tool_call_with_content() -> None:
    """RT02：正文或未注册名称不改变单工具路由。"""

    responses = [
        make_ai_response(
            valid_count=1,
            content="我需要调用工具进行计算。",
        ),
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "unknown-tool-call",
                    name="unknown_tool",
                ),
            ],
        ),
    ]

    for response in responses:
        state = make_routing_state(response)

        before_response = deepcopy(response.model_dump())

        assert_route_success(state, "tools")

        assert state["tool_calls"] == 0

        assert len(state["messages"]) == 3

        assert state["messages"][-1] is response

        assert response.model_dump() == before_response


def test_route_rejects_invalid_tool_call() -> None:
    """RI01：只有非法请求时不能正常结束。"""

    for invalid_count in (1, 2):
        response = make_ai_response(
            valid_count=0,
            invalid_count=invalid_count,
        )

        state = make_routing_state(response)

        assert_route_error(
            state,
            expected_type=ToolError,
            expected_code="INVALID_TOOL_CALL",
        )

        assert len(response.tool_calls) == 0

        assert len(response.invalid_tool_calls) == invalid_count


def test_route_invalid_call_precedes_single_valid_call() -> None:
    """RI02：非法请求优先于单工具正常路由。"""

    response = make_ai_response(
        valid_count=1,
        invalid_count=1,
    )

    state = make_routing_state(response)

    before_response = deepcopy(response.model_dump())

    assert_route_error(
        state,
        expected_type=ToolError,
        expected_code="INVALID_TOOL_CALL",
    )

    assert response.model_dump() == before_response


def test_route_invalid_call_precedes_multiple_valid_calls() -> None:
    """RI03：非法请求优先于多工具数量限制。"""

    response = make_ai_response(
        valid_count=2,
        invalid_count=1,
    )

    state = make_routing_state(response)

    before_response = deepcopy(response.model_dump())

    assert_route_error(
        state,
        expected_type=ToolError,
        expected_code="INVALID_TOOL_CALL",
    )

    assert len(response.tool_calls) == 2

    assert len(response.invalid_tool_calls) == 1

    assert response.model_dump() == before_response


def test_route_invalid_call_precedes_tool_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RI04：非法请求优先于已耗尽的工具额度。"""

    setup_logging("DEBUG")

    cases = [
        (1, 0),
        (1, 1),
        (1, 2),
        (2, 1),
    ]

    for executed_count, valid_count in cases:
        response = make_ai_response(
            valid_count=valid_count,
            invalid_count=1,
        )

        state = make_second_round_state(
            response,
        )

        state["tool_calls"] = executed_count

        assert_route_error(
            state,
            expected_type=ToolError,
            expected_code="INVALID_TOOL_CALL",
        )

        assert state["tool_calls"] == executed_count

    captured = capsys.readouterr()

    assert captured.err.count("Agent routing rejected tool request: code=INVALID_TOOL_CALL") == len(
        cases
    )

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err
    assert TEST_CALL_ID not in captured.err

    assert INVALID_JSON_MARKER not in captured.err

    assert "invalid-call-0" not in captured.err


def test_route_rejects_multiple_tool_calls() -> None:
    """RM01：首轮多个合法工具请求应被拒绝。"""

    response = AIMessage(
        content="",
        tool_calls=[
            make_tool_call(
                "multiple-call-001",
                name="add_numbers",
            ),
            make_tool_call(
                "multiple-call-002",
                name="another_tool",
            ),
        ],
    )

    state = make_routing_state(response)

    assert_route_error(
        state,
        expected_type=ToolError,
        expected_code=("MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"),
    )

    assert state["tool_calls"] == 0

    assert len(response.tool_calls) == 2


def test_route_rejects_multiple_calls_without_deduplication() -> None:
    """RM02：多个同名请求仍然属于多个工具请求。"""

    for count in (2, 3):
        response = make_ai_response(
            valid_count=count,
        )

        state = make_routing_state(response)

        before_calls = deepcopy(response.tool_calls)

        assert all(call["name"] == "add_numbers" for call in response.tool_calls)

        assert len({call["id"] for call in response.tool_calls}) == count

        assert_route_error(
            state,
            expected_type=ToolError,
            expected_code=("MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"),
        )

        assert len(response.tool_calls) == count

        assert response.tool_calls == before_calls


def test_route_rejects_second_single_tool_call() -> None:
    """RL01：工具执行后再次请求工具必须拒绝。"""

    response = make_ai_response(
        valid_count=1,
    )

    state = make_second_round_state(
        response,
    )

    assert state["llm_calls"] == 2
    assert state["tool_calls"] == 1

    assert len(state["messages"]) == 5

    assert_route_error(
        state,
        expected_type=ToolError,
        expected_code="TOOL_CALL_LIMIT_EXCEEDED",
    )

    assert state["tool_calls"] == 1

    assert state["messages"][-1] is response

    assert len(response.tool_calls) == 1


def test_route_tool_limit_precedes_multiple_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RL02：第二轮工具额度限制优先于请求数量限制。"""

    setup_logging("DEBUG")

    for count in (2, 3):
        response = make_ai_response(
            valid_count=count,
        )

        state = make_second_round_state(
            response,
        )

        assert_route_error(
            state,
            expected_type=ToolError,
            expected_code="TOOL_CALL_LIMIT_EXCEEDED",
        )

        assert len(response.tool_calls) == count

        assert state["tool_calls"] == 1

    captured = capsys.readouterr()

    assert (
        captured.err.count("Agent routing rejected tool request: code=TOOL_CALL_LIMIT_EXCEEDED")
        == 2
    )

    assert "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED" not in captured.err

    assert TEST_CALL_ID not in captured.err


def test_route_tool_limit_boundary() -> None:
    """RL03：工具上限判断必须包含等于和超过上限。"""

    allowed_state = make_routing_state(
        make_ai_response(valid_count=1),
        tool_calls=MAX_TOOL_CALLS - 1,
    )

    assert_route_success(
        allowed_state,
        "tools",
    )

    for executed_count in (
        MAX_TOOL_CALLS,
        MAX_TOOL_CALLS + 1,
    ):
        requested_state = make_second_round_state(
            make_ai_response(valid_count=1),
        )

        requested_state["tool_calls"] = executed_count

        assert_route_error(
            requested_state,
            expected_type=ToolError,
            expected_code="TOOL_CALL_LIMIT_EXCEEDED",
        )

        finished_state = make_second_round_state(
            AIMessage(content="最终回答"),
        )

        finished_state["tool_calls"] = executed_count

        assert_route_success(
            finished_state,
            "end",
        )


def test_route_rejects_invalid_messages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RV01：拒绝缺失、空列表及其他非法消息字段。"""

    setup_logging("DEBUG")

    missing: dict[str, object] = dict(make_routing_state(AIMessage(content="READY")))

    del missing["messages"]

    assert_route_error(
        cast(AgentState, missing),
        expected_type=AgentError,
        expected_code="INVALID_AGENT_STATE",
    )

    invalid_values: list[object] = [
        None,
        [],
        "private-invalid-message-marker",
        {"content": "invalid"},
        (AIMessage(content="tuple"),),
        [
            HumanMessage(content="valid message"),
            "invalid-element",
        ],
        [
            "invalid-history-element",
            AIMessage(content="valid last message"),
        ],
    ]

    for value in invalid_values:
        malformed: dict[str, object] = dict(make_routing_state(AIMessage(content="READY")))

        malformed["messages"] = value

        assert_route_error(
            cast(AgentState, malformed),
            expected_type=AgentError,
            expected_code="INVALID_AGENT_STATE",
        )

    captured = capsys.readouterr()

    assert (
        captured.err.count("Agent routing rejected state: code=INVALID_AGENT_STATE")
        == len(invalid_values) + 1
    )

    assert TEST_QUERY not in captured.err
    assert TEST_PROMPT not in captured.err

    assert "private-invalid-message-marker" not in captured.err


def test_route_rejects_non_ai_last_message() -> None:
    """RV02：不得使用历史 AIMessage 替代最新消息。"""

    invalid_last_messages: list[BaseMessage] = [
        HumanMessage(content="human message"),
        SystemMessage(content="system message"),
        ToolMessage(
            content="579",
            name="add_numbers",
            tool_call_id="historical-call",
        ),
    ]

    for message in invalid_last_messages:
        state = make_routing_state(
            make_ai_response(valid_count=1),
        )

        state["messages"].append(message)

        assert_route_error(
            state,
            expected_type=AgentError,
            expected_code="INVALID_AGENT_STATE",
        )

        assert state["messages"][-1] is message

    history_state = make_second_round_state(
        AIMessage(content="final response"),
    )

    history_state["messages"].pop()

    history_state["llm_calls"] = 1

    assert isinstance(
        history_state["messages"][-1],
        ToolMessage,
    )

    assert_route_error(
        history_state,
        expected_type=AgentError,
        expected_code="INVALID_AGENT_STATE",
    )


def test_route_rejects_invalid_counters() -> None:
    """RV03：拒绝非法工具计数及模型计数。"""

    invalid_tool_counters: list[object] = [
        -1,
        True,
        False,
        1.0,
        "1",
        None,
    ]

    invalid_llm_counters: list[object] = [
        -1,
        0,
        MAX_LLM_CALLS + 1,
        True,
        False,
        1.0,
        "1",
        None,
    ]

    counter_cases = (
        ("tool_calls", invalid_tool_counters),
        ("llm_calls", invalid_llm_counters),
    )

    for field_name, invalid_values in counter_cases:
        missing: dict[str, object] = dict(make_routing_state(AIMessage(content="READY")))

        del missing[field_name]

        assert_route_error(
            cast(AgentState, missing),
            expected_type=AgentError,
            expected_code="INVALID_AGENT_STATE",
        )

        for value in invalid_values:
            malformed: dict[str, object] = dict(make_routing_state(AIMessage(content="READY")))

            malformed[field_name] = value

            assert_route_error(
                cast(AgentState, malformed),
                expected_type=AgentError,
                expected_code="INVALID_AGENT_STATE",
            )

    # 基础状态校验必须优先于工具策略判断。
    invalid_response = make_ai_response(
        valid_count=1,
        invalid_count=1,
    )

    invalid_counter_state = make_routing_state(
        invalid_response,
        llm_calls=0,
    )

    assert_route_error(
        invalid_counter_state,
        expected_type=AgentError,
        expected_code="INVALID_AGENT_STATE",
    )


def test_route_does_not_mutate_state() -> None:
    """RS01：重复路由不得修改状态或消息对象。"""

    cases: list[
        tuple[
            AgentState,
            Literal["tools", "end"] | None,
            str | None,
        ]
    ] = [
        (
            make_routing_state(AIMessage(content="READY")),
            "end",
            None,
        ),
        (
            make_routing_state(make_ai_response(valid_count=1)),
            "tools",
            None,
        ),
        (
            make_routing_state(make_ai_response(invalid_count=1)),
            None,
            "INVALID_TOOL_CALL",
        ),
        (
            make_routing_state(make_ai_response(valid_count=2)),
            None,
            "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
        ),
        (
            make_second_round_state(make_ai_response(valid_count=1)),
            None,
            "TOOL_CALL_LIMIT_EXCEEDED",
        ),
    ]

    for state, expected_route, expected_code in cases:
        original_list = state["messages"]

        original_messages = list(original_list)

        before = snapshot_state(state)

        response = state["messages"][-1]

        assert isinstance(response, AIMessage)

        original_tool_calls = response.tool_calls

        original_invalid_calls = response.invalid_tool_calls

        original_llm_count = state["llm_calls"]
        original_tool_count = state["tool_calls"]

        # 重复执行同一个路由决策两次。
        for _ in range(2):
            if expected_route is not None:
                assert expected_code is None

                assert_route_success(
                    state,
                    expected_route,
                )

            else:
                assert expected_code is not None

                assert_route_error(
                    state,
                    expected_type=ToolError,
                    expected_code=expected_code,
                )

            assert state["messages"] is original_list

            assert len(state["messages"]) == len(original_messages)

            assert all(
                actual is original
                for actual, original in zip(
                    state["messages"],
                    original_messages,
                    strict=True,
                )
            )

            assert response.tool_calls is original_tool_calls

            assert response.invalid_tool_calls is original_invalid_calls

            assert state["llm_calls"] == original_llm_count

            assert state["tool_calls"] == original_tool_count

            assert snapshot_state(state) == before
