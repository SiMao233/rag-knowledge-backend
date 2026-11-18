"""BaseRepository 通用主键查询。"""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.common.repository import BaseRepository
from app.modules.agent.management.model import Agent


@pytest.mark.asyncio
async def test_get_by_id_delegates_to_session() -> None:
    db = AsyncMock()
    repo = BaseRepository(db, Agent)
    entity_id = uuid4()

    assert await repo.get_by_id(entity_id) is db.get.return_value
    db.get.assert_awaited_once_with(Agent, entity_id)
