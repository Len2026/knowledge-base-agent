"""LangChain 消息体系学习与验证。"""

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
)


def test_message_types() -> None:
    """验证不同消息对象的类型。"""

    system = SystemMessage(content="你是一名知识库助手。")
    human = HumanMessage(content="什么是 RAG？")
    ai = AIMessage(content="RAG 是检索增强生成。")

    assert isinstance(system, BaseMessage)
    assert isinstance(human, BaseMessage)
    assert isinstance(ai, BaseMessage)

    assert system.type == "system"
    assert human.type == "human"
    assert ai.type == "ai"


def test_message_content() -> None:
    """验证消息内容。"""

    message = HumanMessage(content="什么是 Agent？")

    assert message.content == "什么是 Agent？"


def test_message_list() -> None:
    """验证不同类型的消息可以组成统一列表。"""

    messages: list[BaseMessage] = [
        SystemMessage(content="你是一名智能助手。"),
        HumanMessage(content="你好"),
        AIMessage(content="你好，有什么可以帮助你？"),
    ]

    assert len(messages) == 3

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)


def test_multi_turn_messages() -> None:
    """验证多轮对话消息的追加与顺序。"""

    messages: list[BaseMessage] = [
        SystemMessage(content="你是一名智能助手。"),
        HumanMessage(content="我叫 Len。"),
    ]

    messages.append(AIMessage(content="你好，Len！"))

    messages.append(HumanMessage(content="你还记得我叫什么吗？"))

    assert len(messages) == 4

    assert [message.type for message in messages] == [
        "system",
        "human",
        "ai",
        "human",
    ]

    assert messages[-1].content == "你还记得我叫什么吗？"


def test_ai_message_usage_metadata() -> None:
    """验证 AIMessage 的 Token 使用信息。"""

    response = AIMessage(
        content="测试回答",
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
    )

    usage = response.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 20
    assert usage["output_tokens"] == 10
    assert usage["total_tokens"] == 30


def test_ai_message_without_usage_metadata() -> None:
    """验证 Token 使用信息允许缺失。"""

    response = AIMessage(content="测试回答")

    assert response.usage_metadata is None


def test_ai_message_response_metadata() -> None:
    """验证 AIMessage 响应元数据。"""

    response = AIMessage(
        content="测试回答",
        response_metadata={
            "model_name": "mock-model",
            "finish_reason": "stop",
        },
    )

    assert response.response_metadata["model_name"] == "mock-model"
    assert response.response_metadata["finish_reason"] == "stop"


def test_structured_message_content() -> None:
    """验证消息支持结构化内容列表。"""

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "请解释这段内容。",
            }
        ]
    )

    assert isinstance(message.content, list)

    block = message.content[0]

    assert isinstance(block, dict)
    assert block["type"] == "text"
    assert block["text"] == "请解释这段内容。"


def test_messages_serialization() -> None:
    """验证消息序列化后能够保留消息类型。"""

    messages: list[BaseMessage] = [
        HumanMessage(content="你好"),
        AIMessage(content="你好，欢迎使用 Knowledge Agent。"),
    ]

    data = messages_to_dict(messages)

    assert len(data) == 2
    assert data[0]["type"] == "human"
    assert data[1]["type"] == "ai"


def test_messages_round_trip() -> None:
    """验证序列化与反序列化的完整转换。"""

    original: list[BaseMessage] = [
        SystemMessage(content="你是一名智能助手。"),
        HumanMessage(content="什么是 RAG？"),
        AIMessage(
            content="RAG 是检索增强生成。",
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        ),
    ]

    data = messages_to_dict(original)
    restored = messages_from_dict(data)

    assert len(restored) == len(original)

    for before, after in zip(original, restored):
        assert type(before) is type(after)
        assert before.content == after.content

    response = restored[-1]

    assert isinstance(response, AIMessage)
    assert response.usage_metadata == {
        "input_tokens": 20,
        "output_tokens": 10,
        "total_tokens": 30,
    }
