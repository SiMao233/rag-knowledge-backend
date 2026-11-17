"""知识库上传前置校验：解析器不支持的格式必须在建文档前拒绝。"""

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from starlette.datastructures import UploadFile

from app.core.exceptions import ValidateError
from app.modules.knowledge.service import KnowledgeService


def _upload(filename: str | None) -> UploadFile:
    return UploadFile(file=io.BytesIO(b"x"), filename=filename)


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_extension() -> None:
    service = KnowledgeService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=SimpleNamespace(status=1))

    with pytest.raises(ValidateError):
        await service.upload_document(_upload("a.csv"), uuid4(), uuid4())


@pytest.mark.asyncio
async def test_upload_rejects_missing_extension() -> None:
    service = KnowledgeService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=SimpleNamespace(status=1))

    with pytest.raises(ValidateError):
        await service.upload_document(_upload("noext"), uuid4(), uuid4())
