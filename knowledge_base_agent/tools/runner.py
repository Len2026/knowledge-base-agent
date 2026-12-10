"""单工具调用闭环与消息流程控制模块。"""

import logging

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
)

from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)


class SingleToolRunner:
    """执行最多一次工具调用的最小闭环。"""

    def __init__(
        self,
        client: LLMClient,
        executor: ToolExecutor,
    ) -> None:
        self._client = client
        self._executor = executor

    @staticmethod
    def _prepare_messages(
        messages: list[BaseMessage],
    ) -> list[BaseMessage]:
        """校验输入消息并创建独立的历史列表。"""

        if not isinstance(messages, list):
            raise ToolError(
                message="输入消息必须为列表",
                code="INVALID_TOOL_MESSAGES",
            )

        if not messages:
            raise ToolError(
                message="输入消息列表不能为空",
                code="INVALID_TOOL_MESSAGES",
            )

        if not all(isinstance(message, BaseMessage) for message in messages):
            raise ToolError(
                message="消息列表包含非法消息对象",
                code="INVALID_TOOL_MESSAGES",
            )

        if not isinstance(messages[-1], HumanMessage):
            raise ToolError(
                message="最后一条输入消息必须为用户消息",
                code="INVALID_TOOL_MESSAGES",
            )

        return list(messages)

    @staticmethod
    def _select_tool_call(
        response: AIMessage,
    ) -> ToolCall | None:
        """检查首次模型响应并选择唯一工具请求。"""

        if response.invalid_tool_calls:
            raise ToolError(
                message="模型生成了非法工具请求",
                code="INVALID_TOOL_CALL",
            )

        if len(response.tool_calls) > 1:
            raise ToolError(
                message="当前仅支持一次工具调用",
                code="MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
            )

        if not response.tool_calls:
            return None

        return response.tool_calls[0]

    @staticmethod
    def _validate_final_response(
        response: AIMessage,
    ) -> None:
        """检查第二次模型响应是否满足结束条件。"""

        if response.invalid_tool_calls:
            raise ToolError(
                message="模型生成了非法工具请求",
                code="INVALID_TOOL_CALL",
            )

        if response.tool_calls:
            raise ToolError(
                message="已达到单工具调用次数限制",
                code="TOOL_CALL_LIMIT_EXCEEDED",
            )

    def run(
        self,
        messages: list[BaseMessage],
    ) -> AIMessage:
        """同步执行单工具调用闭环。"""

        mode = "sync"

        logger.debug(
            "Tool runner started: mode=%s",
            mode,
        )

        try:
            history = self._prepare_messages(messages)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected input: mode=%s, code=%s",
                mode,
                exc.code,
            )
            raise

        first_response = self._client.invoke(list(history))

        logger.debug(
            "Model response: mode=%s, round=1, tool_calls=%d, invalid_tool_calls=%d",
            mode,
            len(first_response.tool_calls),
            len(first_response.invalid_tool_calls),
        )

        try:
            tool_call = self._select_tool_call(first_response)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected response: mode=%s, "
                "round=1, code=%s, tool_calls=%d, "
                "invalid_tool_calls=%d",
                mode,
                exc.code,
                len(first_response.tool_calls),
                len(first_response.invalid_tool_calls),
            )
            raise

        if tool_call is None:
            logger.info(
                "Tool runner completed: mode=%s, llm_calls=1, tool_calls=0",
                mode,
            )
            return first_response

        tool_message = self._executor.execute(tool_call)

        history.extend(
            [
                first_response,
                tool_message,
            ]
        )

        final_response = self._client.invoke(list(history))

        try:
            self._validate_final_response(final_response)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected response: mode=%s, "
                "round=2, code=%s, tool_calls=%d, "
                "invalid_tool_calls=%d",
                mode,
                exc.code,
                len(final_response.tool_calls),
                len(final_response.invalid_tool_calls),
            )
            raise

        logger.info(
            "Tool runner completed: mode=%s, llm_calls=2, tool_calls=1",
            mode,
        )

        return final_response

    async def arun(
        self,
        messages: list[BaseMessage],
    ) -> AIMessage:
        """异步执行单工具调用闭环。"""

        mode = "async"

        logger.debug(
            "Tool runner started: mode=%s",
            mode,
        )

        try:
            history = self._prepare_messages(messages)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected input: mode=%s, code=%s",
                mode,
                exc.code,
            )
            raise

        first_response = await self._client.ainvoke(list(history))

        logger.debug(
            "Model response: mode=%s, round=1, tool_calls=%d, invalid_tool_calls=%d",
            mode,
            len(first_response.tool_calls),
            len(first_response.invalid_tool_calls),
        )

        try:
            tool_call = self._select_tool_call(first_response)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected response: mode=%s, "
                "round=1, code=%s, tool_calls=%d, "
                "invalid_tool_calls=%d",
                mode,
                exc.code,
                len(first_response.tool_calls),
                len(first_response.invalid_tool_calls),
            )
            raise

        if tool_call is None:
            logger.info(
                "Tool runner completed: mode=%s, llm_calls=1, tool_calls=0",
                mode,
            )
            return first_response

        tool_message = await self._executor.aexecute(tool_call)

        history.extend(
            [
                first_response,
                tool_message,
            ]
        )

        final_response = await self._client.ainvoke(list(history))

        try:
            self._validate_final_response(final_response)

        except ToolError as exc:
            logger.warning(
                "Tool runner rejected response: mode=%s, "
                "round=2, code=%s, tool_calls=%d, "
                "invalid_tool_calls=%d",
                mode,
                exc.code,
                len(final_response.tool_calls),
                len(final_response.invalid_tool_calls),
            )
            raise

        logger.info(
            "Tool runner completed: mode=%s, llm_calls=2, tool_calls=1",
            mode,
        )

        return final_response
