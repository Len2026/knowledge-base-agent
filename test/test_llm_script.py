"""LLM 命令行验证脚本测试。"""

from unittest.mock import patch

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.core.exceptions import ConfigurationError
from scripts import test_llm as llm_script

pytestmark = pytest.mark.usefixtures("restore_logger")


def test_default_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证默认运行模式不会主动选择真实请求。"""

    monkeypatch.setattr("sys.argv", ["test_llm.py"])

    args = llm_script.parse_args()

    assert args.mode == "check"


@pytest.mark.parametrize(
    "mode",
    ["check", "sync", "async", "multi"],
)
def test_valid_modes(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证所有合法的命令行模式。"""

    monkeypatch.setattr(
        "sys.argv",
        ["test_llm.py", "--mode", mode],
    )

    args = llm_script.parse_args()

    assert args.mode == mode


def test_invalid_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法模式会被 argparse 拒绝。"""

    monkeypatch.setattr(
        "sys.argv",
        ["test_llm.py", "--mode", "unknown"],
    )

    with pytest.raises(SystemExit) as exc_info:
        llm_script.parse_args()

    assert exc_info.value.code == 2


def test_build_messages() -> None:
    """验证基础消息列表的结构。"""

    messages = llm_script.build_messages("什么是 RAG？")

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    assert messages[0].content == llm_script.SYSTEM_PROMPT
    assert messages[1].content == "什么是 RAG？"


def test_print_response_without_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证缺少可选 Token 信息时正常输出。"""

    response = AIMessage(content="测试回答")

    llm_script.print_response(response)

    output = capsys.readouterr().out

    assert "测试回答" in output
    assert "当前响应未提供 Token 统计信息" in output
    assert "Model: unknown" in output


def test_check_mode_does_not_send_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证默认检查模式不会发送模型请求。"""

    monkeypatch.setattr("sys.argv", ["test_llm.py"])

    monkeypatch.setattr(
        llm_script,
        "get_settings",
        lambda: Settings(),
    )

    with (
        patch.object(llm_script, "create_chat_model") as mock_factory,
        patch.object(llm_script, "LLMClient") as mock_client,
    ):
        mock_factory.return_value.model_name = "mock-model"

        exit_code = llm_script.main()

        mock_factory.assert_called_once()
        mock_client.assert_called_once_with(mock_factory.return_value)

        mock_client.return_value.invoke.assert_not_called()
        mock_client.return_value.ainvoke.assert_not_called()

    output = capsys.readouterr().out

    assert exit_code == 0
    assert "No API request was sent" in output


def test_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证脚本能够正确处理配置错误。"""

    monkeypatch.setattr("sys.argv", ["test_llm.py"])

    with patch.object(
        llm_script,
        "get_settings",
        side_effect=ConfigurationError(
            message="模拟配置错误",
            code="INVALID_LLM_CONFIG",
        ),
    ):
        exit_code = llm_script.main()

    output = capsys.readouterr().err

    assert exit_code == 1
    assert "INVALID_LLM_CONFIG" in output
    assert "模拟配置错误" not in output
