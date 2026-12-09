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
