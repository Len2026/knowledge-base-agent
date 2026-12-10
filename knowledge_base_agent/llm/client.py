"""大语言模型统一调用客户端。"""

import logging
from time import perf_counter

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from knowledge_base_agent.core.exceptions import LLMError

logger = logging.getLogger(__name__)


def _map_api_error(exc: APIError) -> LLMError:
    """将 OpenAI SDK 异常转换为项目统一异常。"""

    if isinstance(exc, AuthenticationError):
        return LLMError(
            message="模型 API 认证失败",
            code="LLM_AUTH_ERROR",
        )

    if isinstance(exc, RateLimitError):
        return LLMError(
            message="模型 API 请求受到限制",
            code="LLM_RATE_LIMIT",
        )

    if isinstance(exc, APITimeoutError):
        return LLMError(
            message="模型 API 请求超时",
            code="LLM_TIMEOUT",
        )

    if isinstance(exc, APIConnectionError):
        return LLMError(
            message="无法连接模型 API 服务",
            code="LLM_CONNECTION_ERROR",
        )

    return LLMError(
        message="模型 API 请求失败",
        code="LLM_REQUEST_ERROR",
    )


class LLMClient:
    """统一的大语言模型调用客户端。"""

    def __init__(
        self,
        model: Runnable[LanguageModelInput, BaseMessage],
    ) -> None:
        self._model = model

    def invoke(
        self,
        messages: list[BaseMessage],
    ) -> AIMessage:
        """同步调用模型并返回完整响应。"""

        start = perf_counter()

        logger.debug(
            "Sending %d messages in sync mode",
            len(messages),
        )

        try:
            response = self._model.invoke(messages)

        except APIError as exc:
            error = _map_api_error(exc)

            self._log_failure(error, start)

            raise error from exc

        return self._process_response(response, start)

    async def ainvoke(
        self,
        messages: list[BaseMessage],
    ) -> AIMessage:
        """异步调用模型并返回完整响应。"""

        start = perf_counter()

        logger.debug(
            "Sending %d messages in async mode",
            len(messages),
        )

        try:
            response = await self._model.ainvoke(messages)

        except APIError as exc:
            error = _map_api_error(exc)

            self._log_failure(error, start)

            raise error from exc

        return self._process_response(response, start)

    def _process_response(
        self,
        response: BaseMessage,
        start: float,
    ) -> AIMessage:
        """校验模型响应并记录调用统计。"""

        if not isinstance(response, AIMessage):
            error = LLMError(
                message="模型返回了非预期的消息类型",
                code="LLM_REQUEST_ERROR",
            )

            self._log_failure(error, start)

            raise error

        elapsed = perf_counter() - start

        logger.info(
            "Model request completed in %.3f seconds",
            elapsed,
        )

        usage = response.usage_metadata

        if usage is not None:
            logger.debug(
                "Token usage: input=%d, output=%d, total=%d",
                usage["input_tokens"],
                usage["output_tokens"],
                usage["total_tokens"],
            )

        return response

    @staticmethod
    def _log_failure(
        error: LLMError,
        start: float,
    ) -> None:
        """记录失败信息，不输出 SDK 原始异常内容。"""

        elapsed = perf_counter() - start

        logger.error(
            "Model request failed: code=%s, elapsed=%.3f seconds",
            error.code,
            elapsed,
        )
