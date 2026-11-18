"""用量数据范围唯一规则：超管或指定权限 → 全局，否则仅本人。"""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.modules.system.permission.repository import PermissionRepository


@pytest.mark.asyncio
async def test_resolve_data_scope() -> None:
    repo = PermissionRepository(db=None)
    user_id = uuid4()

    repo.is_superuser = AsyncMock(return_value=True)
    assert await repo.resolve_data_scope(user_id, "usage:stat:all") is None

    repo.is_superuser = AsyncMock(return_value=False)
    repo.get_user_permission_codes = AsyncMock(return_value={"usage:stat:all"})
    assert await repo.resolve_data_scope(user_id, "usage:stat:all") is None

    repo.get_user_permission_codes = AsyncMock(return_value=set())
    assert await repo.resolve_data_scope(user_id, "usage:stat:all") == user_id
