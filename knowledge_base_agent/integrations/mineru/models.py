"""只建模 MinerU v4 必需的响应字段。服务端扩展字段不进入业务记录。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$")]


class _Response(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="ignore", hide_input_in_errors=True)


class Envelope(_Response):
    code: int | str
    data: object = Field(default=None, repr=False)


class UploadBatch(_Response):
    batch_id: Identifier
    file_urls: list[SecretStr] = Field(min_length=1, max_length=1, repr=False)


class ExtractResult(_Response):
    data_id: Identifier
    state: Literal["waiting-file", "pending", "running", "converting", "done", "failed"]
    full_zip_url: SecretStr | None = Field(default=None, repr=False)


class BatchResult(_Response):
    batch_id: Identifier
    extract_result: list[ExtractResult]
