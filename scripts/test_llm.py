"""LLM 真实 API 调用验证脚本。"""

import argparse
import asyncio
import logging

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from knowledge_base_agent.config.settings import get_settings
from knowledge_base_agent.core.exceptions import (
    ConfigurationError,
    LLMError,
)
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model

logger = logging.getLogger("knowledge_base_agent.scripts.test_llm")

SYSTEM_PROMPT = "你是一名知识库助手，请使用简洁的中文回答问题。"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="Knowledge Agent LLM 真实调用验证")

    parser.add_argument(
        "--mode",
        choices=["check", "sync", "async", "multi"],
        default="check",
        help="选择验证模式，默认只检查客户端初始化",
    )

    return parser.parse_args()


def build_messages(query: str) -> list[BaseMessage]:
    """构造基础对话消息。"""

    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]


def print_response(response: AIMessage) -> None:
    """显示模型回答及可用的 Token 统计。"""

    print("\n========== 模型回答 ==========")
    print(response.content)

    print("\n========== Token 使用统计 ==========")

    usage = response.usage_metadata

    if usage is None:
        print("当前响应未提供 Token 统计信息")
    else:
        print(f"Input tokens:  {usage['input_tokens']}")
        print(f"Output tokens: {usage['output_tokens']}")
        print(f"Total tokens:  {usage['total_tokens']}")

    print("\n========== 响应信息 ==========")

    metadata = response.response_metadata

    print(f"Model: {metadata.get('model_name', 'unknown')}")
    print(f"Finish reason: {metadata.get('finish_reason', 'unknown')}")


def run_sync(client: LLMClient) -> None:
    """执行同步模型调用。"""

    messages = build_messages("请用两句话解释什么是 RAG。")

    response = client.invoke(messages)

    print_response(response)


async def run_async(client: LLMClient) -> None:
    """执行异步模型调用。"""

    messages = build_messages("请用两句话解释什么是 AI Agent。")

    response = await client.ainvoke(messages)

    print_response(response)


def run_multi_turn(client: LLMClient) -> None:
    """执行两轮对话，验证历史消息传递。"""

    messages = build_messages("请记住本次测试编号是 KB-2026，并简短回复确认。")

    print("\n========== 第一轮对话 ==========")

    first_response = client.invoke(messages)

    print_response(first_response)

    messages.append(first_response)

    messages.append(HumanMessage(content="刚才的测试编号是什么？"))

    print("\n========== 第二轮对话 ==========")

    second_response = client.invoke(messages)

    print_response(second_response)


def main() -> int:
    """执行指定的 LLM 验证模式。"""

    args = parse_args()

    setup_logging("INFO")

    try:
        settings = get_settings()

        setup_logging(settings.app.log_level)

        model = create_chat_model(settings)

        client = LLMClient(model)

        print(f"Provider: {settings.llm.provider}")
        print(f"Configured model: {model.model_name}")
        print(f"Mode: {args.mode}")

        if args.mode == "check":
            print("LLM client initialized successfully")
            print("No API request was sent")

        elif args.mode == "sync":
            run_sync(client)

        elif args.mode == "async":
            asyncio.run(run_async(client))

        elif args.mode == "multi":
            run_multi_turn(client)

    except (ConfigurationError, LLMError) as exc:
        logger.error(
            "LLM verification failed: code=%s",
            exc.code,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
