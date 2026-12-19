"""MC01–MC14：真实同步客户端，替换 HTTP 传输、单调时钟和等待。"""

import json
import logging
from collections.abc import Iterator
from io import BytesIO

import httpx
import pytest
from pydantic import SecretStr

from knowledge_base_agent.config.settings import MinerUSettings
from knowledge_base_agent.core.exceptions import ConfigurationError, MinerUError
from knowledge_base_agent.integrations.mineru.client import MinerUClient

TOKEN = "offline-test-token"
SIGN = "private-signature"
UPLOAD = f"https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/a?sig={SIGN}"
ZIP = f"https://cdn-mineru.openxlab.org.cn/pdf/a.zip?sig={SIGN}"
DATA = "7a11e084-3c49-42ed-8ca8-af72d0328cf8-1"
BATCH = "batch-1"


def _ok(data: object) -> httpx.Response:
    return httpx.Response(200, json={"code": 0, "data": data, "trace_id": "ok"})


def _ticket(url: str = UPLOAD) -> httpx.Response:
    return _ok({"batch_id": BATCH, "file_urls": [url]})


def _task(state: str = "done", **extra: object) -> dict[str, object]:
    task: dict[str, object] = {"state": state, "data_id": DATA}
    if state == "done":
        task["full_zip_url"] = ZIP
    return {**task, **extra}


def _batch(*items: object, batch_id: str = BATCH) -> httpx.Response:
    return _ok({"batch_id": batch_id, "extract_result": items})


class FakeClock:
    def __init__(self) -> None:
        self.now = 10.0
        self.delays: list[float] = []

    def sleep(self, delay: float) -> None:
        assert delay > 0
        self.now += delay
        self.delays.append(delay)


class Exchange:
    def __init__(self) -> None:
        self.replies: list[httpx.Response | Exception] = []
        self.requests: list[httpx.Request] = []
        self.clock = FakeClock()

    def send(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert self.replies, "发出了计划外请求"
        response = self.replies.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def client(self, **options: object) -> MinerUClient:
        settings = MinerUSettings.model_validate({"api_token": TOKEN, **options})
        return MinerUClient(
            settings,
            transport=httpx.MockTransport(self.send),
            clock=lambda: self.clock.now,
            sleep=self.clock.sleep,
        )


class Chunks(httpx.SyncByteStream):
    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks = chunks
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self) -> None:
        self.closed = True


def _safe(error: MinerUError, code: str) -> None:
    assert error.code == code
    for private in (SIGN, TOKEN, "remote-internal"):
        assert private not in str(error)


class TestUpload:
    def test_request_url(self) -> None:
        """MC01：只申请一条上传链接，响应对象不展示签名。"""
        http = Exchange()
        http.replies = [_ticket()]
        with http.client() as client:
            ticket = client.request_upload(DATA)
        assert ticket.batch_id == BATCH
        assert ticket.file_urls[0].get_secret_value() == UPLOAD
        assert SIGN not in repr(ticket)
        (request,) = http.requests
        assert request.method == "POST"
        assert str(request.url) == "https://mineru.net/api/v4/file-urls/batch"
        assert request.headers["authorization"] == f"Bearer {TOKEN}"

    def test_request_parameters(self) -> None:
        """MC02：显式传入模型、语言、文件名、业务 ID 和四类超时。"""
        http = Exchange()
        http.replies = [_ticket()]
        with http.client(
            model_version="pipeline",
            language="en",
            connect_timeout=4,
            read_timeout=8,
            write_timeout=9,
            pool_timeout=2,
        ) as client:
            client.request_upload(DATA)
        (request,) = http.requests
        assert json.loads(request.content) == {
            "files": [{"name": "source.pdf", "data_id": DATA}],
            "language": "en",
            "model_version": "pipeline",
        }
        assert request.extensions["timeout"] == {"connect": 4, "read": 8, "write": 9, "pool": 2}

    def test_signed_put(self) -> None:
        """MC03：PUT 只发原始字节，禁止自动重试和跳转。"""
        pdf = b"%PDF-1.7\n" + b"x" * 70000
        for reply in (
            httpx.Response(200),
            httpx.Response(503),
            httpx.WriteTimeout(SIGN),
            httpx.Response(307, headers={"Location": "https://example.invalid/"}),
        ):
            http = Exchange()
            http.replies = [reply]
            with http.client() as client:
                if isinstance(reply, httpx.Response) and reply.status_code == 200:
                    client.upload_pdf(SecretStr(UPLOAD), BytesIO(pdf), len(pdf))
                else:
                    with pytest.raises(MinerUError) as exc:
                        client.upload_pdf(SecretStr(UPLOAD), BytesIO(pdf), len(pdf))
                    _safe(exc.value, "MINERU_UPLOAD_ERROR")
            (request,) = http.requests
            assert request.method == "PUT" and request.content == pdf
            assert str(request.url) == UPLOAD and request.headers["content-length"] == str(len(pdf))
            assert (
                "content-type" not in request.headers and "transfer-encoding" not in request.headers
            )
            assert not http.clock.delays

    def test_auth_isolation(self, caplog: pytest.LogCaptureFixture) -> None:
        """MC04：签名地址不复用认证和 Cookie，HTTP 日志不暴露令牌或签名。"""
        http = Exchange()
        ticket = _ticket()
        ticket.headers["set-cookie"] = "session=private"
        http.replies = [
            ticket,
            httpx.Response(200),
            _batch(_task()),
            httpx.Response(200, content=b"zip"),
        ]
        with caplog.at_level(logging.DEBUG), http.client() as client:
            batch = client.request_upload(DATA)
            client.upload_pdf(batch.file_urls[0], BytesIO(b"abc"), 3)
            url = client.wait_for_result(batch.batch_id, DATA)
            client.download_zip(url, BytesIO())
        assert [r.method for r in http.requests] == ["POST", "PUT", "GET", "GET"]
        for i, request in enumerate(http.requests):
            assert "cookie" not in request.headers
            if i in (0, 2):
                assert request.headers["Authorization"] == f"Bearer {TOKEN}"
            else:
                assert "Authorization" not in request.headers
        assert TOKEN not in caplog.text and SIGN not in caplog.text


class TestPolling:
    def test_progress(self) -> None:
        """MC05：全部过渡状态都可轮询，成功后立即停止。"""
        http = Exchange()
        states = ("waiting-file", "pending", "converting", "running", "done")
        http.replies = [_batch(_task(state)) for state in states]
        with http.client() as client:
            assert client.wait_for_result(BATCH, DATA).get_secret_value() == ZIP
        assert http.clock.delays == [3, 3, 3, 3]
        assert len(http.requests) == 5
        for request in http.requests:
            assert request.url.path == f"/api/v4/extract-results/batch/{BATCH}"

    def test_match_exact_task(self) -> None:
        """MC06：按双 ID 唯一匹配，禁止直接取首项。"""
        http = Exchange()
        other = _task("failed", data_id="other")
        http.replies = [
            _batch(other, _task()),
            _batch(other),
            _batch(_task(), _task()),
            _batch(_task(), batch_id="wrong"),
            _batch(),
            _batch({"state": "running"}),
        ]
        with http.client() as client:
            assert client.wait_for_result(BATCH, DATA).get_secret_value() == ZIP
            for _ in range(5):
                with pytest.raises(MinerUError) as exc:
                    client.wait_for_result(BATCH, DATA)
                _safe(exc.value, "MINERU_RESPONSE_INVALID")

    def test_parse_failure(self) -> None:
        """MC07：失败状态不重试，不回显远端错误文本。"""
        http = Exchange()
        http.replies = [_batch(_task("failed", err_msg="remote-internal"))]
        with http.client() as client, pytest.raises(MinerUError) as exc:
            client.wait_for_result(BATCH, DATA)
        _safe(exc.value, "MINERU_PARSE_FAILED")
        assert not http.clock.delays and len(http.requests) == 1

    def test_deadline(self) -> None:
        """MC08：退避与正常轮询共用总预算，最后一轮截断超时和等待。"""
        http = Exchange()
        http.replies = [httpx.Response(503), _batch(_task("running")), _batch(_task("pending"))]
        with (
            http.client(poll_interval=3, poll_timeout=5) as client,
            pytest.raises(MinerUError) as exc,
        ):
            client.wait_for_result(BATCH, DATA)
        _safe(exc.value, "MINERU_POLL_TIMEOUT")
        assert http.clock.delays == [1, 3, 1]
        assert [r.extensions["timeout"]["read"] for r in http.requests] == [5, 4, 1]
        assert http.clock.now == 15

        class LateResponse(Exchange):
            def send(self, request: httpx.Request) -> httpx.Response:
                self.clock.now += 6
                return super().send(request)

        late = LateResponse()
        late.replies = [_batch(_task())]
        with late.client(poll_timeout=5) as client, pytest.raises(MinerUError) as exc:
            client.wait_for_result(BATCH, DATA)
        _safe(exc.value, "MINERU_POLL_TIMEOUT")
        assert len(late.requests) == 1 and not late.clock.delays


class TestFailures:
    def test_authentication(self) -> None:
        """MC09：凭据按需校验，HTTP 和业务认证失败使用同一错误码。"""
        http = Exchange()
        with http.client(api_token=" ") as client, pytest.raises(MinerUError) as exc:
            client.request_upload(DATA)
        _safe(exc.value, "MINERU_AUTH_ERROR")
        with (
            http.client(base_url="http://mineru.net/api/v4") as client,
            pytest.raises(ConfigurationError),
        ):
            client.request_upload(DATA)
        assert not http.requests
        http.replies = [
            httpx.Response(401),
            httpx.Response(403),
            httpx.Response(200, json={"code": "A0202", "msg": TOKEN}),
            httpx.Response(200, json={"code": "A0211"}),
        ]
        with http.client() as client:
            for _ in range(4):
                with pytest.raises(MinerUError) as exc:
                    client.wait_for_result(BATCH, DATA)
                _safe(exc.value, "MINERU_AUTH_ERROR")
        assert not http.clock.delays

    def test_retry_safe_get(self) -> None:
        """MC10：429、5xx、瞬时网络错误有限重试，普通 4xx 不重试。"""
        http = Exchange()
        http.replies = [httpx.Response(429), httpx.ReadTimeout(TOKEN), _batch(_task())]
        with http.client() as client:
            assert client.wait_for_result(BATCH, DATA).get_secret_value() == ZIP
        assert http.clock.delays == [1, 2]
        for statuses in ((503, 502, 500), (400,), (302,)):
            http = Exchange()
            http.replies = [httpx.Response(status) for status in statuses]
            with http.client() as client, pytest.raises(MinerUError) as exc:
                client.wait_for_result(BATCH, DATA)
            _safe(exc.value, "MINERU_REQUEST_ERROR")
            assert len(http.requests) == len(statuses)

    def test_post_never_retried(self) -> None:
        """MC11：POST 不因超时、过载和业务错误而重复创建批次。"""
        for reply in (
            httpx.ReadTimeout(TOKEN),
            httpx.Response(429),
            httpx.Response(500),
            httpx.Response(200, json={"code": -60001, "msg": "remote-internal"}),
        ):
            http = Exchange()
            http.replies = [reply]
            with http.client() as client, pytest.raises(MinerUError) as exc:
                client.request_upload(DATA)
            _safe(exc.value, "MINERU_REQUEST_ERROR")
            assert len(http.requests) == 1 and not http.clock.delays

    def test_invalid_responses_and_urls(self) -> None:
        """MC12：损坏响应、错误批次、未知状态和越界地址全部拒绝。"""
        http = Exchange()
        http.replies = [
            httpx.Response(200, content=b"not json"),
            httpx.Response(200, json={"code": False}),
            _ok({"file_urls": [UPLOAD], "batch_id": "../id"}),
            _ok({"batch_id": BATCH, "file_urls": [UPLOAD, UPLOAD]}),
            _ticket(UPLOAD.replace("https:", "http:")),
            _ticket(UPLOAD.replace(".com/", ".com.evil.invalid/")),
            _ticket(UPLOAD.replace("https://", "https://user@")),
        ]
        with http.client() as client:
            for _ in range(len(http.replies)):
                with pytest.raises(MinerUError) as exc:
                    client.request_upload(DATA)
                _safe(exc.value, "MINERU_RESPONSE_INVALID")
            http.replies = [
                _batch(_task("unknown")),
                _batch(_task(full_zip_url=None)),
                _batch(_task(full_zip_url="https://127.0.0.1/foo")),
                _batch(_task(full_zip_url=ZIP + "#fragment")),
            ]
            for _ in range(len(http.replies)):
                with pytest.raises(MinerUError) as exc:
                    client.wait_for_result(BATCH, DATA)
                _safe(exc.value, "MINERU_RESPONSE_INVALID")
        assert all(r.url.host == "mineru.net" for r in http.requests)


class TestDownload:
    def test_stream_zip(self) -> None:
        """MC13：下载中断后按 GET 策略重新下载，清除前一次的部分字节。"""
        http = Exchange()
        broken = Chunks(b"stale-long-payload", httpx.ReadError(SIGN))
        ok = Chunks(b"PK", b"1234")
        http.replies = [httpx.Response(200, stream=broken), httpx.Response(200, stream=ok)]
        target = BytesIO()
        with http.client() as client:
            client.download_zip(SecretStr(ZIP), target)
        assert target.read() == b"PK1234"
        assert broken.closed and ok.closed
        assert http.clock.delays == [1] and len(http.requests) == 2

    def test_download_limit_and_failure(self) -> None:
        """MC14：头部超限、无长度超限、截断、空包、重定向和失败都不能交给解析器。"""
        for reply in (
            httpx.Response(200, headers={"content-length": "6"}, stream=Chunks(b"123456")),
            httpx.Response(200, stream=Chunks(b"123", b"456")),
            httpx.Response(200, headers={"content-length": "4"}, stream=Chunks(b"123")),
            httpx.Response(200, content=b""),
            httpx.Response(302, headers={"location": "https://example.invalid"}),
            httpx.Response(403),
            httpx.Response(503),
            httpx.ReadTimeout(SIGN),
        ):
            http = Exchange()
            http.replies = [reply]
            target = BytesIO()
            with (
                http.client(max_zip_bytes=5, max_retries=0) as client,
                pytest.raises(MinerUError) as exc,
            ):
                client.download_zip(SecretStr(ZIP), target)
            _safe(exc.value, "MINERU_DOWNLOAD_ERROR")
            assert len(http.requests) == 1 and len(target.getvalue()) <= 5
            if isinstance(reply, httpx.Response):
                assert reply.is_closed
