"""按受信异常类型与错误码共同分类。响应与日志不使用原始异常文本。"""

import logging
from typing import get_args

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError
from starlette.exceptions import HTTPException

from knowledge_base_agent.api.schemas import Action, ErrorDetail, ErrorOut
from knowledge_base_agent.conversations.models import FailureCode
from knowledge_base_agent.conversations.service import RequestFailed
from knowledge_base_agent.core.exceptions import (
    AgentError,
    AppError,
    ConfigurationError,
    ConversationError,
    LLMError,
    RepositoryError,
    RetrievalError,
    ToolError,
)
from knowledge_base_agent.documents.models import UUID4String

logger = logging.getLogger(__name__)
_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)

# 6.4 将已受理的失败归一为 ConversationError。预检也可能直接返回原领域异常。
_CONVERSATION: dict[str, tuple[int, Action]] = {
    "VALIDATION_ERROR": (422, "fix_input"),
    "WEB_SEARCH_NOT_READY": (503, "check_service"),
    "WEB_SEARCH_UNAVAILABLE": (503, "check_request"),
    "WEB_SEARCH_TIMEOUT": (504, "check_request"),
    "WEB_SEARCH_RATE_LIMIT": (429, "check_request"),
    "WEB_SEARCH_INVALID_RESPONSE": (502, "new_request"),
    "WEB_SEARCH_DENIED": (403, "fix_input"),
    "SESSION_NOT_FOUND": (404, "fix_input"),
    "REQUEST_NOT_FOUND": (404, "fix_input"),
    "SESSION_BUSY": (409, "retry_same"),
    "REQUEST_IN_PROGRESS": (409, "check_request"),
    "IDEMPOTENCY_CONFLICT": (409, "fix_input"),
    "REQUEST_FAILED": (409, "new_request"),
    "CHAT_BUSY": (429, "retry_same"),
    "CHAT_NOT_READY": (503, "check_service"),
    "CHAT_TIMEOUT": (504, "check_request"),
    "ANSWER_TOO_LARGE": (502, "new_request"),
}
_GROUPS: tuple[tuple[type[AppError], int, set[str]], ...] = (
    (AgentError, 403, {"REMOTE_CONTEXT_DENIED", "WEB_SEARCH_DENIED"}),
    (ToolError, 403, {"WEB_SEARCH_DENIED", "REMOTE_CONTEXT_DENIED"}),
    (ToolError, 422, {"VALIDATION_ERROR"}),
    (AgentError, 503, {"AGENT_TRACING_ENABLED"}),
    (
        AgentError,
        502,
        {
            "AGENT_INVALID_FINAL_RESPONSE",
            "AGENT_INVALID_CITATION",
            "AGENT_SEARCH_REQUIRED",
            "AGENT_LLM_CALL_LIMIT_EXCEEDED",
            "INVALID_TOOL_CALL",
            "TOOL_CALL_LIMIT_EXCEEDED",
            "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
        },
    ),
    (
        ToolError,
        502,
        {
            "INVALID_TOOL_CALL",
            "INVALID_TOOL_ARGUMENTS",
            "INVALID_TOOL_RESULT",
            "TOOL_CALL_LIMIT_EXCEEDED",
            "TOOL_NOT_FOUND",
            "TOOL_EXECUTION_ERROR",
        },
    ),
    (LLMError, 429, {"LLM_RATE_LIMIT"}),
    (LLMError, 502, {"LLM_REQUEST_ERROR"}),
    (LLMError, 503, {"LLM_CONNECTION_ERROR", "LLM_AUTH_ERROR"}),
    (LLMError, 504, {"LLM_TIMEOUT"}),
    (ConfigurationError, 503, {"INVALID_LLM_CONFIG", "INVALID_MONGO_CONFIG"}),
    (
        RepositoryError,
        503,
        {
            "MONGO_CONNECTION_ERROR",
            "MONGO_WRITE_ERROR",
            "MONGO_INDEX_ERROR",
            "MONGO_STATE_UNKNOWN",
        },
    ),
    (RetrievalError, 429, {"SEARCH_BUSY"}),
    (RetrievalError, 504, {"SEARCH_TIMEOUT"}),
    (
        RetrievalError,
        503,
        {
            "UNCALIBRATED",
            "CALIBRATION_MISMATCH",
            "INDEX_NOT_READY",
            "INDEX_ACTIVE_CHANGED",
            "INDEX_RECIPE_CHANGED",
            "INDEX_CATALOG_INVALID",
            "SOURCE_STALE",
            "SOURCE_UNAVAILABLE",
            "SEARCH_FAILED",
            "SEARCH_CLOSED",
            "MILVUS_CONNECTION_ERROR",
        },
    ),
)
_MESSAGES = {
    400: "请求头无效。",
    403: "请先明确授权发送本次问题、必要的历史和资料片段。",
    404: "未找到指定资源。",
    405: "此资源不支持该请求方法。",
    409: "请求与当前会话状态冲突。",
    413: "请求体过大。",
    415: "请使用 UTF-8 编码的 application/json。",
    422: "请检查请求字段、标识和分页参数。",
    429: "服务繁忙，请稍后再试。",
    500: "服务内部错误。",
    502: "本轮未能生成可用回答。",
    503: "服务暂不可用，请检查就绪状态。",
    504: "本次请求超时，请先查询原请求状态。",
}
_CONFLICTS = {
    "WEB_SEARCH_DENIED": "请明确授权本次网页搜索。",
    "REQUEST_IN_PROGRESS": "本次提问正在处理，请查询请求状态。",
    "SESSION_BUSY": "当前会话有其他问题正在处理。",
    "IDEMPOTENCY_CONFLICT": "此标识已经用于不同的请求内容。",
    "REQUEST_FAILED": "原请求已失败，重新执行需使用新请求标识。",
    "MONGO_STATE_UNKNOWN": "无法确认写入结果，请先核对原请求。",
}
_HTTP = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "BODY_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
}


def _classify(exc: Exception, has_request: bool) -> tuple[int, str, Action]:
    if isinstance(exc, RequestValidationError):
        return 422, "VALIDATION_ERROR", "fix_input"
    if isinstance(exc, HTTPException) and exc.status_code in _HTTP:
        return exc.status_code, _HTTP[exc.status_code], "fix_input"
    if isinstance(exc, AppError) and type(exc.code) is str:
        code = exc.code
        if isinstance(exc, ConversationError) and code in _CONVERSATION:
            status, action = _CONVERSATION[code]
            return status, code, action
        for kind, status, allowed in _GROUPS:
            if not isinstance(exc, (kind, ConversationError)) or code not in allowed:
                continue
            if status in (403, 422):
                return status, code, "fix_input"
            if status == 502:
                return status, code, "new_request"
            if code == "MONGO_STATE_UNKNOWN" or status in (429, 504):
                return status, code, "check_request"
            if has_request and isinstance(exc, (ConversationError, RepositoryError, LLMError)):
                return status, code, "check_request"
            return status, code, "check_service"
    return 500, "INTERNAL_ERROR", "check_request" if has_request else "none"


def project_error(exc: Exception, request_id: object) -> tuple[int, ErrorDetail]:
    """JSON 与流内错误共享类型、错误码及公开字段检查。"""
    try:
        rid = _UUID.validate_python(request_id)
    except ValidationError:
        rid = None
    status, code, action = _classify(exc, rid is not None)
    cause: FailureCode | None = None
    if isinstance(exc, RequestFailed) and exc.cause_code in get_args(FailureCode):
        cause = exc.cause_code
    if status >= 500:
        logger.warning("http status=%d code=%s", status, code)
    return status, ErrorDetail(
        code=code,
        message=_CONFLICTS.get(code, _MESSAGES[status]),
        request_id=rid,
        cause_code=cause,
        next_action=action,
    )


async def error_response(request: Request, exc: Exception) -> JSONResponse:
    status, detail = project_error(exc, getattr(request.state, "request_id", None))
    body = ErrorOut(error=detail)
    headers = {}
    if isinstance(exc, HTTPException) and status == 405 and exc.headers:
        if (allow := exc.headers.get("Allow")) in {"GET", "POST"}:
            headers["Allow"] = allow
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)
