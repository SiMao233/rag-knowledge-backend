"""会话重命名：归属校验、空白拒绝与标题更新。"""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.exceptions import BizError, NotFoundError
from app.modules.ai.conversation.schema import ConversationRename
from app.modules.ai.conversation.service import ConversationService


class _FakeRepo:
    def __init__(self, conv) -> None:
        self.conv = conv

    async def get_by_id(self, conv_id):
        return self.conv if self.conv and self.conv.id == conv_id else None

    async def update(self, conv):
        self.conv = conv
        return conv


def _service(conv=None) -> ConversationService:
    svc = object.__new__(ConversationService)
    svc.conv_repo = _FakeRepo(conv)
    return svc


def _conv(user_id):
    now = datetime.now(UTC)
    return SimpleNamespace(
        id=uuid4(),
        agent_id=uuid4(),
        user_id=user_id,
        title="旧名称",
        status="active",
        create_time=now,
        update_time=now,
    )


@pytest.mark.asyncio
async def test_rename_updates_title() -> None:
    user_id = uuid4()
    conv = _conv(user_id)
    out = await _service(conv).rename_conversation(
        conv.id, ConversationRename(title="  新名称  "), user_id
    )
    assert out.title == "新名称"
    assert conv.title == "新名称"


@pytest.mark.asyncio
async def test_rename_rejects_blank_title() -> None:
    user_id = uuid4()
    conv = _conv(user_id)
    with pytest.raises(BizError):
        await _service(conv).rename_conversation(conv.id, ConversationRename(title="   "), user_id)


@pytest.mark.asyncio
async def test_rename_checks_ownership() -> None:
    conv = _conv(uuid4())
    with pytest.raises(BizError):
        await _service(conv).rename_conversation(conv.id, ConversationRename(title="x"), uuid4())


@pytest.mark.asyncio
async def test_rename_missing_conversation() -> None:
    with pytest.raises(NotFoundError):
        await _service(None).rename_conversation(
            uuid4(), ConversationRename(title="x"), uuid4()
        )


def test_rename_schema_rejects_empty_and_overlong() -> None:
    with pytest.raises(ValidationError):
        ConversationRename(title="")
    with pytest.raises(ValidationError):
        ConversationRename(title="x" * 256)
