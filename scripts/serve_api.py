"""仅在本机启动单 worker JSON / SSE API。默认禁止外发和写入图检查点。"""

import argparse
import json
import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import NoReturn

import uvicorn
from starlette.types import ASGIApp

from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.bootstrap.chat_runtime import open_chat_runtime
from knowledge_base_agent.config.settings import load_settings
from knowledge_base_agent.core.exceptions import ConfigurationError


class SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid arguments. See --help.\n")


def loopback(host: str) -> str:
    # 不解析任意主机名，localhost 固定映射到 IPv4 回环。
    if host.lower() == "localhost":
        return "127.0.0.1"
    if host not in {"127.0.0.1", "::1"}:
        raise ConfigurationError("只允许本机回环地址", code="INVALID_API_HOST")
    return host


def server_config(app: ASGIApp, host: str, port: int) -> uvicorn.Config:
    return uvicorn.Config(
        app,
        host=loopback(host),
        port=port,
        workers=1,
        reload=False,
        interface="asgi3",
        loop="asyncio",
        http="h11",
        ws="none",
        lifespan="on",
        proxy_headers=False,
        access_log=False,
        log_config=None,
        server_header=False,
    )


@contextmanager
def quiet_console() -> Iterator[None]:
    """仅限独立命令进程。防止框架、第三方库或启动异常输出请求、路径与连接信息。"""
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            yield
    finally:
        logging.disable(previous)


def main(argv: Sequence[str] | None = None) -> int:
    parser = SafeParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--allow-remote-context",
        action="store_true",
        help="允许启用知识问答。每个请求还需要单独授权",
    )
    parser.add_argument(
        "--checkpoint-sqlite",
        action="store_true",
        help="在已获许可的问答服务启用图边界存储，不授予外发许可",
    )
    parser.add_argument(
        "--allow-web-search", action="store_true", help="允许装配网页搜索，仍须模型及逐次授权"
    )
    args = parser.parse_args(argv)
    if args.allow_web_search and not args.allow_remote_context:
        parser.error("网页搜索需要远程上下文许可")
    try:
        with quiet_console():
            cfg = load_settings()
            host = loopback(cfg.app.api_host)
            if args.checkpoint_sqlite or args.allow_web_search:
                app = create_app(
                    runtime_factory=lambda: open_chat_runtime(
                        cfg,
                        allow_remote_context=args.allow_remote_context,
                        checkpoint_sqlite=args.checkpoint_sqlite,
                        **({"allow_web_search": True} if args.allow_web_search else {}),
                    )
                )
            else:
                app = create_app(cfg, allow_remote_context=args.allow_remote_context)
            server = uvicorn.Server(server_config(app, host, cfg.app.api_port))
        print(
            json.dumps(
                {
                    "status": "STARTING",
                    "host": host,
                    "port": cfg.app.api_port,
                    "workers": 1,
                    "allow_remote_context": args.allow_remote_context,
                }
            ),
            flush=True,
        )
        with quiet_console():
            server.run()
        if not server.started:
            raise RuntimeError
    except KeyboardInterrupt:
        return 130
    except ConfigurationError as exc:
        code = "INVALID_API_HOST" if exc.code == "INVALID_API_HOST" else "INVALID_CONFIG"
    except (Exception, SystemExit):
        code = "SERVER_FAILED"
    else:
        return 0
    print(json.dumps({"status": "FAILED", "error_code": code}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
