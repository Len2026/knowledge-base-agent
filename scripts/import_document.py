"""5A 单文件导入入口。正常执行向 stdout 输出一行 ImportResult JSON。"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from knowledge_base_agent.config.settings import MinerUSettings, Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError, ConfigurationError
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.documents.import_service import DocumentImportService
from knowledge_base_agent.documents.models import (
    ImportOutcome,
    ImportResult,
    ParseContext,
    ParsedDocument,
)
from knowledge_base_agent.documents.parsers.mineru_parser import MinerUParser
from knowledge_base_agent.documents.parsers.text_parser import TextParser
from knowledge_base_agent.documents.protocol import MinerUTaskObserver
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.mineru.client import MinerUClient

logger = logging.getLogger("knowledge_base_agent.scripts.import_document")

# 仅处理入口处的异常。服务返回的安全业务消息直接沿用。
_ERRORS = {
    "CONFIGURATION_ERROR": "配置加载失败，请核对环境变量、.env 内容和 UTF-8 编码",
    "INVALID_LOG_LEVEL": "日志级别配置不合法",
    "INVALID_DEFAULT_USER": "默认用户不能为空",
    "INVALID_MONGO_CONFIG": "请检查 MONGODB_URI、MONGODB_DATABASE 和默认用户配置",
    "MONGO_CONNECTION_ERROR": "无法连接 MongoDB",
    "MONGO_INDEX_ERROR": "文档索引初始化失败",
    "MONGO_READ_ERROR": "文档记录读取失败",
    "MONGO_WRITE_ERROR": "文档记录写入失败",
    "MONGO_STATE_UNKNOWN": "数据库写入结果未确认，请先核对 MongoDB",
    "STORAGE_PATH_ERROR": "请检查 DATA_DIR 路径",
    "DOCUMENT_INTERRUPTED": "导入已中断，请核对文档状态后再操作",
    "DOCUMENT_INTERNAL_ERROR": "导入发生内部错误，请核对文档状态",
}


@dataclass(frozen=True, slots=True)
class ScriptArgs:
    file: Path
    retry_failed: bool
    recover_processing: bool
    allow_remote_pdf: bool


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse 的原始提示可能回显误传的密钥、签名地址或本地绝对路径。
        self.print_usage(sys.stderr)
        self.exit(
            2,
            "Expected exactly one --file PATH and supported options. "
            "Do not combine --retry-failed and --recover-processing. See --help.\n",
        )


def parse_args(argv: Sequence[str] | None = None) -> ScriptArgs:
    """只解析参数。保留路径原貌，由 LocalStorage 检查文件与链接。"""
    parser = _ArgumentParser(
        prog="uv run python -m scripts.import_document",
        description="Import one MD, TXT or PDF file. COMPLETED means the 5A files are ready.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--file", action="append", required=True, metavar="PATH", help="One local input file."
    )
    parser.add_argument(
        "--allow-remote-pdf",
        action="store_true",
        help="Allow this PDF to be uploaded to MinerU for parsing.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--retry-failed", action="store_true", help="Start a new attempt for a FAILED document."
    )
    mode.add_argument(
        "--recover-processing",
        action="store_true",
        help="After confirming the old process stopped, mark PROCESSING as FAILED. No retry.",
    )
    ns = parser.parse_args(argv)
    files: list[str] = ns.file
    if len(files) != 1 or not files[0].strip() or "\x00" in files[0]:
        parser.error("invalid input path")
    return ScriptArgs(
        file=Path(files[0]),
        retry_failed=ns.retry_failed,
        recover_processing=ns.recover_processing,
        allow_remote_pdf=ns.allow_remote_pdf,
    )


def _close(close: Callable[[], None]) -> None:
    try:
        close()
    except Exception:
        # 关闭异常不能覆盖业务结果或正在传播的 Ctrl+C。
        logger.warning("导入客户端关闭失败，请核对本次执行结果")


def _load_settings() -> Settings:
    """补充 .env 的文件访问与编码错误，不泄漏底层路径或文件内容。"""
    try:
        return load_settings()
    except (OSError, UnicodeError):
        raise ConfigurationError("无法读取配置文件") from None


@dataclass(frozen=True, slots=True)
class _LazyPDFParser:
    """符合 DocumentParser 协议，仅在服务真正要求解析时创建 HTTP 客户端。"""

    settings: MinerUSettings

    def parse(
        self,
        original_file: Path,
        context: ParseContext,
        output_dir: Path,
        *,
        on_mineru_task: MinerUTaskObserver | None = None,
    ) -> ParsedDocument:
        client = MinerUClient(self.settings)
        try:
            return MinerUParser(client).parse(
                original_file, context, output_dir, on_mineru_task=on_mineru_task
            )
        finally:
            _close(client.close)


def _run(args: ScriptArgs, settings: Settings) -> ImportResult:
    """只负责装配。去重、授权检查、领取、发布和失败恢复均由服务决定。"""
    user_id = settings.app.default_user_id
    if not user_id.strip():
        raise ConfigurationError("默认用户不能为空", code="INVALID_DEFAULT_USER")
    storage = LocalStorage(settings.app.data_dir, settings.document.max_file_bytes)
    mongo = create_mongo_client(settings.mongo)
    try:
        repository = MongoDocumentRepository(mongo, settings.mongo.database, user_id=user_id)
        service = DocumentImportService(
            user_id=user_id,
            repository=repository,
            storage=storage,
            text_parser=TextParser(),
            pdf_parser=_LazyPDFParser(settings.mineru) if args.allow_remote_pdf else None,
        )
        return service.import_file(
            args.file,
            retry_failed=args.retry_failed,
            recover_processing=args.recover_processing,
            allow_remote_pdf=args.allow_remote_pdf,
        )
    finally:
        _close(mongo.close)


def _failure(code: str) -> ImportResult:
    # 不把配置异常、底层驱动报错或其异常链拼接进 JSON。
    safe = code if code in _ERRORS else "DOCUMENT_INTERNAL_ERROR"
    return ImportResult(outcome=ImportOutcome.FAILED, error_code=safe, message=_ERRORS[safe])


def _exit_code(result: ImportResult) -> int:
    if result.outcome in (ImportOutcome.IMPORTED, ImportOutcome.SKIPPED_DUPLICATE):
        return 0
    if result.error_code == "MONGO_STATE_UNKNOWN":
        return 4
    if result.error_code in (
        "DOCUMENT_STATE_CONFLICT",
        "DOCUMENT_RETRY_REQUIRED",
        "DOCUMENT_INTERRUPTED",  # 人工恢复仍需另一次 --retry-failed。
    ):
        return 3
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """帮助和参数错误沿用 argparse 的 SystemExit。其余路径统一输出业务 JSON。"""
    try:
        args = parse_args(argv)
        settings = _load_settings()
        setup_logging(settings.app.log_level)
        result = _run(args, settings)
        code = _exit_code(result)
    except KeyboardInterrupt:
        result = _failure("DOCUMENT_INTERRUPTED")
        code = 130
    except AppError as exc:
        result = _failure(exc.code)
        code = _exit_code(result)
    except Exception:
        # 未预期异常已从服务层传播到进程边界。返回非零退出码，不公开 traceback。
        result = _failure("DOCUMENT_INTERNAL_ERROR")
        code = 1

    if result.error_code is not None:
        print(f"import_document: {result.error_code}", file=sys.stderr)
    # ASCII 转义让 Windows 控制台、管道和文件重定向都能无损读取中文与非 BMP 字符。
    print(result.model_dump_json(ensure_ascii=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
