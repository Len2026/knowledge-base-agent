"""项目公共异常定义。"""


class AppError(Exception):
    """应用异常基类。"""

    def __init__(
        self,
        message: str,
        code: str = "APP_ERROR",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ConfigurationError(AppError):
    """应用配置缺失或配置不合法。"""

    def __init__(
        self,
        message: str,
        code: str = "CONFIGURATION_ERROR",
    ) -> None:
        super().__init__(message=message, code=code)


class LLMError(AppError):
    """大语言模型调用或响应处理异常。"""

    def __init__(
        self,
        message: str,
        code: str = "LLM_ERROR",
    ) -> None:
        super().__init__(message=message, code=code)


class ToolError(AppError):
    """工具注册、参数校验或执行异常。"""

    def __init__(
        self,
        message: str,
        code: str = "TOOL_ERROR",
    ) -> None:
        super().__init__(message=message, code=code)


class AgentError(AppError):
    """Agent 状态、流程控制或执行结果异常。"""

    def __init__(
        self,
        message: str,
        code: str = "AGENT_ERROR",
    ) -> None:
        super().__init__(message=message, code=code)
