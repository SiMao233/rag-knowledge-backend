"""文件上传/预览的安全边界：扩展名白名单、服务端 MIME、SVG 强制下载。"""

import io
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from starlette.datastructures import UploadFile

from app.core.exceptions import ValidateError
from app.modules.file.api import _file_response
from app.modules.file.model import SysFile
from app.modules.file.service import FileContent, FileService, media_type_for_ext


def _upload(filename: str | None) -> UploadFile:
    return UploadFile(file=io.BytesIO(b"x"), filename=filename)


@pytest.mark.asyncio
async def test_upload_rejects_missing_extension() -> None:
    with pytest.raises(ValidateError):
        await FileService(db=None).upload(_upload("noext"), None)  # type: ignore[arg-type]


def test_media_type_is_derived_from_extension() -> None:
    assert media_type_for_ext("pdf") == "application/pdf"
    assert media_type_for_ext(None) == "application/octet-stream"


def test_svg_preview_is_forced_to_attachment() -> None:
    record = SysFile(
        id=uuid4(),
        name="x.svg",
        storage_key="k",
        content_type="text/html",
        size=1,
        ext="svg",
        sha256=None,
        uploader_id=None,
        biz_type=None,
        status=1,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )
    response = _file_response(FileContent(record=record, data=b"<svg/>"), inline=True)

    assert response.headers["content-type"] == "image/svg+xml"
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["x-content-type-options"] == "nosniff"
