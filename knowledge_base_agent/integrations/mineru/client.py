"""同步 MinerU v4。仅控制面持有 Bearer，签名地址单独校验，不跟随重定向。"""

import re
import time
from collections.abc import Callable
from types import TracebackType
from typing import BinaryIO, Self, TypeVar

import httpx
from pydantic import SecretStr, ValidationError

from knowledge_base_agent.config.settings import MinerUSettings
from knowledge_base_agent.core.exceptions import ConfigurationError, MinerUError
from knowledge_base_agent.integrations.mineru.models import BatchResult, Envelope, UploadBatch

_UPLOAD_HOST = "mineru.oss-cn-shanghai.aliyuncs.com"
_DOWNLOAD_HOST = "cdn-mineru.openxlab.org.cn"
_MAX_JSON = 1_048_576
_CHUNK = 64 * 1024
_T = TypeVar("_T")


def _invalid() -> MinerUError:
    return MinerUError("MinerU 响应格式或任务身份不合法", code="MINERU_RESPONSE_INVALID")


def _auth_error() -> MinerUError:
    return MinerUError("MinerU 认证失败，请检查访问令牌", code="MINERU_AUTH_ERROR")


def _signed_url(secret: SecretStr, host: str) -> httpx.URL:
    raw = secret.get_secret_value()
    # 原始 authority 和 HTTPX 实际解析结果都必须满足白名单，不匹配任意云存储子域。
    if not raw.startswith(f"https://{host}/") or any(
        ch in "\\#" or ord(ch) <= 32 or ord(ch) == 127 for ch in raw
    ):
        raise _invalid()
    try:
        url = httpx.URL(raw)
    except (httpx.InvalidURL, ValueError):
        raise _invalid() from None
    if url.host != host or url.userinfo or url.path == "/":
        raise _invalid()
    return url


def _envelope(response: httpx.Response, checkpoint: Callable[[], None]) -> object:
    data = bytearray()
    for chunk in response.iter_bytes():
        checkpoint()
        if len(data) + len(chunk) > _MAX_JSON:
            raise _invalid()
        data.extend(chunk)
    try:
        envelope = Envelope.model_validate_json(data)
    except ValidationError:
        raise _invalid() from None
    if envelope.code in ("A0202", "A0211", 401, 403):
        raise _auth_error()
    if envelope.code != 0:
        raise MinerUError("MinerU 拒绝本次请求", code="MINERU_REQUEST_ERROR")
    return envelope.data


class MinerUClient:
    """使用 HTTPX 同步传输层。每次请求独立组装，没有共享认证、Cookie 和 URL 日志。"""

    def __init__(
        self,
        settings: MinerUSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._transport = (
            transport if transport is not None else httpx.HTTPTransport(trust_env=False, retries=0)
        )
        self._clock = clock
        self._sleep = sleep

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._transport.close()

    def _remaining(self, deadline: float) -> float:
        left = deadline - self._clock()
        if left <= 0:
            raise MinerUError("MinerU 轮询超时", code="MINERU_POLL_TIMEOUT")
        return left

    def _pause(self, delay: float, deadline: float | None) -> None:
        self._sleep(delay if deadline is None else min(delay, self._remaining(deadline)))
        if deadline is not None:
            self._remaining(deadline)

    def _send(
        self,
        request: httpx.Request,
        consume: Callable[[httpx.Response], _T],
        *,
        error_code: str,
        deadline: float | None = None,
    ) -> _T:
        """仅 GET 可重试。开始请求、读取响应、退避均共享原有轮询截止时间。"""
        cfg = self.settings
        retry_limit = cfg.max_retries if request.method == "GET" else 0
        request.headers["Accept-Encoding"] = "identity"
        for attempt in range(retry_limit + 1):
            if attempt:
                # 仅 GET 能进入此分支。每次重试独立记录新的超时预算。
                request = httpx.Request("GET", request.url, headers=request.headers)
            left = self._remaining(deadline) if deadline is not None else float("inf")
            request.extensions["timeout"] = httpx.Timeout(
                connect=min(cfg.connect_timeout, left),
                read=min(cfg.read_timeout, left),
                write=min(cfg.write_timeout, left),
                pool=min(cfg.pool_timeout, left),
            ).as_dict()
            try:
                response = self._transport.handle_request(request)
                try:
                    if deadline is not None:
                        self._remaining(deadline)
                    status = response.status_code
                    if status in (401, 403) and "Authorization" in request.headers:
                        raise _auth_error()
                    if response.is_success:
                        if (
                            response.headers.get("content-encoding", "identity").lower()
                            != "identity"
                        ):
                            raise MinerUError("不支持的 HTTP 内容编码", code=error_code)
                        result = consume(response)
                        if deadline is not None:
                            self._remaining(deadline)
                        return result
                    if status != 429 and not response.is_server_error:
                        break
                finally:
                    response.close()
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                if deadline is not None:
                    self._remaining(deadline)
            except httpx.HTTPError:
                break
            if attempt < retry_limit:
                self._pause(2 ** min(attempt, 3), deadline)
        raise MinerUError("MinerU HTTP 操作失败", code=error_code)

    def _api(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, object] | None = None,
        deadline: float | None = None,
    ) -> object:
        cfg = self.settings
        token = cfg.api_token.get_secret_value().strip()
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise _auth_error()
        # 控制面只信任本机配置的 HTTPS 基址。远端响应不能改变携带令牌的地址。
        base = cfg.base_url.rstrip("/")
        try:
            endpoint = httpx.URL(base)
        except (httpx.InvalidURL, ValueError):
            raise ConfigurationError("MinerU 接口地址无效", code="INVALID_MINERU_CONFIG") from None
        if (
            endpoint.scheme != "https"
            or not endpoint.host
            or endpoint.userinfo
            or any(ch in base for ch in "?#\\")
            or any(ord(ch) <= 32 for ch in base)
            or cfg.model_version not in ("pipeline", "vlm")
            or not cfg.language.strip()
        ):
            raise ConfigurationError("MinerU PDF 接口配置不合法", code="INVALID_MINERU_CONFIG")
        request = httpx.Request(
            method, base + path, headers={"Authorization": f"Bearer {token}"}, json=payload
        )

        def checkpoint() -> None:
            if deadline is not None:
                self._remaining(deadline)

        return self._send(
            request,
            lambda response: _envelope(response, checkpoint),
            error_code="MINERU_REQUEST_ERROR",
            deadline=deadline,
        )

    def request_upload(self, data_id: str) -> UploadBatch:
        """每次只申请一份 PDF。POST 响应丢失时不自动重建远程任务。"""
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", data_id):
            raise _invalid()
        data = self._api(
            "POST",
            "/file-urls/batch",
            payload={
                "files": [{"name": "source.pdf", "data_id": data_id}],
                "model_version": self.settings.model_version,
                "language": self.settings.language,
            },
        )
        try:
            batch = UploadBatch.model_validate(data)
        except ValidationError:
            raise _invalid() from None
        _signed_url(batch.file_urls[0], _UPLOAD_HOST)
        return batch

    def upload_pdf(self, url: SecretStr, source: BinaryIO, size: int) -> None:
        """发送原始 PDF 字节。签名 PUT 不添加 Content-Type 和 Authorization。"""
        request = httpx.Request(
            "PUT",
            _signed_url(url, _UPLOAD_HOST),
            headers={"Content-Length": str(size)},
            content=iter(lambda: source.read(_CHUNK), b""),
        )
        self._send(request, lambda response: None, error_code="MINERU_UPLOAD_ERROR")

    def wait_for_result(self, batch_id: str, data_id: str) -> SecretStr:
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", batch_id):
            raise _invalid()
        deadline = self._clock() + self.settings.poll_timeout
        while True:
            raw = self._api("GET", f"/extract-results/batch/{batch_id}", deadline=deadline)
            try:
                batch = BatchResult.model_validate(raw)
            except ValidationError:
                raise _invalid() from None
            matches = [item for item in batch.extract_result if item.data_id == data_id]
            if batch.batch_id != batch_id or len(matches) != 1:
                raise _invalid()
            item = matches[0]
            if item.state == "failed":
                raise MinerUError("MinerU 远程解析失败", code="MINERU_PARSE_FAILED")
            if item.state == "done":
                if item.full_zip_url is None:
                    raise _invalid()
                _signed_url(item.full_zip_url, _DOWNLOAD_HOST)
                self._remaining(deadline)
                return item.full_zip_url
            self._pause(self.settings.poll_interval, deadline)

    def download_zip(self, url: SecretStr, target: BinaryIO) -> None:
        """target 由调用者创建并关闭，必须是本次独占且可回卷的临时文件。"""
        request = httpx.Request("GET", _signed_url(url, _DOWNLOAD_HOST))
        limit = self.settings.max_zip_bytes

        def receive(response: httpx.Response) -> None:
            target.seek(0)
            target.truncate()
            header = response.headers.get("content-length")
            if header is not None and not re.fullmatch(r"[0-9]{1,20}", header):
                raise MinerUError("无效的 ZIP 长度", code="MINERU_DOWNLOAD_ERROR")
            expected = int(header) if header is not None else None
            if response.status_code != 200 or (expected is not None and expected > limit):
                raise MinerUError("ZIP 响应不完整或过大", code="MINERU_DOWNLOAD_ERROR")
            count = 0
            for chunk in response.iter_bytes():
                count += len(chunk)
                if count > limit:
                    raise MinerUError("ZIP 下载超出大小限制", code="MINERU_DOWNLOAD_ERROR")
                target.write(chunk)
            if not count or (expected is not None and expected != count):
                raise MinerUError("ZIP 下载不完整", code="MINERU_DOWNLOAD_ERROR")
            target.seek(0)

        self._send(request, receive, error_code="MINERU_DOWNLOAD_ERROR")
