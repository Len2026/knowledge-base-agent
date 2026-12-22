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


class DocumentError(AppError):
    """文档输入、解析契约或业务状态异常。"""

    def __init__(self, message: str, code: str = "DOCUMENT_ERROR") -> None:
        super().__init__(message=message, code=code)


class StorageError(AppError):
    """本地存储及文件完整性异常。"""

    def __init__(self, message: str, code: str = "STORAGE_ERROR") -> None:
        super().__init__(message=message, code=code)


class RepositoryError(AppError):
    """业务仓储或持久化状态异常。"""

    def __init__(self, message: str, code: str = "REPOSITORY_ERROR") -> None:
        super().__init__(message=message, code=code)


class ConversationError(AppError):
    """会话、请求身份或轮次状态冲突。"""

    def __init__(self, message: str, code: str = "CONVERSATION_ERROR") -> None:
        super().__init__(message=message, code=code)


class MinerUError(AppError):
    """MinerU 远程解析与产物处理异常。"""

    def __init__(self, message: str, code: str = "MINERU_ERROR") -> None:
        super().__init__(message=message, code=code)


class RetrievalError(AppError):
    """检索环境、索引或查询失败。"""

    def __init__(self, message: str, code: str = "RETRIEVAL_ERROR") -> None:
        super().__init__(message=message, code=code)
