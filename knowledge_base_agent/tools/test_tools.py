"""仅用于学习、自动化测试和真实 Tool Calling 验证的工具。

本模块中的工具不属于正式 Knowledge Agent 业务工具，
不得自动注册到正式业务工具集合。
"""

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


class AddNumbersInput(BaseModel):
    """整数加法工具的输入参数。"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


@tool(args_schema=AddNumbersInput)
def add_numbers(a: int, b: int) -> int:
    """计算两个整数的和。"""

    return a + b
