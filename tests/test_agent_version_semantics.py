from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.common.enums import AgentStatus, AgentVersionStatus
from app.core.exceptions import BizError
from app.modules.agent.management.model import Agent, AgentVersion
from app.modules.agent.management.schema import (
    AgentConfig,
    AgentPublish,
    AgentRunRequest,
    AgentUpdate,
)
from app.modules.agent.management.service import AgentService
from app.modules.ai.chat.service import AiChatService


def _make_agent(
    *,
    status: str = AgentStatus.RUNNING.value,
    current_version: str = "v1.0.0",
    model_id=None,
    config=None,
) -> Agent:
    return Agent(
        id=uuid4(),
        name="demo-agent",
        code="demo-agent",
        description="demo",
        icon_id=None,
        model_id=model_id,
        organization_id=None,
        config=config
        or {
            "system_prompt": "hello",
            "temperature": 0.7,
            "max_tokens": 1024,
            "tools": [],
            "knowledge_ids": [],
            "memory": {},
        },
        status=status,
        current_version=current_version,
        creator_id=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )


@pytest.mark.asyncio
async def test_update_model_id_marks_running_agent_pending() -> None:
    agent = _make_agent(status=AgentStatus.RUNNING.value, model_id=uuid4())
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock(return_value=agent)

    new_model_id = uuid4()
    updated, old_status = await service.update(agent.id, AgentUpdate(model_id=new_model_id))

    assert old_status == AgentStatus.RUNNING.value
    assert agent.model_id == new_model_id
    assert agent.status == AgentStatus.PENDING.value
    assert updated.status == AgentStatus.PENDING.value


@pytest.mark.asyncio
async def test_update_model_id_does_not_mutate_current_version_snapshot() -> None:
    old_model_id = uuid4()
    new_model_id = uuid4()
    agent = _make_agent(status=AgentStatus.RUNNING.value, model_id=old_model_id)
    version = AgentVersion(
        id=uuid4(),
        agent_id=agent.id,
        version="v1.0.0",
        config={
            "system_prompt": "hello",
            "temperature": 0.7,
            "max_tokens": 1024,
            "tools": [],
            "knowledge_ids": [],
            "memory": {},
        },
        changelog="published",
        status=AgentVersionStatus.PUBLISHED.value,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )

    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock(return_value=agent)

    await service.update(agent.id, AgentUpdate(model_id=new_model_id))

    assert agent.model_id == new_model_id
    assert agent.status == AgentStatus.PENDING.value
    assert version.status == AgentVersionStatus.PUBLISHED.value
    assert version.config["temperature"] == 0.7


@pytest.mark.asyncio
async def test_publish_after_model_change_applies_new_model() -> None:
    old_model_id = uuid4()
    new_model_id = uuid4()
    agent = _make_agent(status=AgentStatus.RUNNING.value, model_id=old_model_id)
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock(side_effect=lambda a: a)
    service.version_repo.get_by_version = AsyncMock(return_value=None)

    async def _create_version(version: AgentVersion):
        version.id = uuid4()
        version.create_time = datetime.now(UTC)
        version.update_time = datetime.now(UTC)
        return version

    service.version_repo.create = AsyncMock(side_effect=_create_version)

    await service.update(agent.id, AgentUpdate(model_id=new_model_id))
    published = await service.publish(agent.id, AgentPublish(version="v2.0.0", changelog="switch model"))

    assert agent.model_id == new_model_id
    assert agent.current_version == "v2.0.0"
    assert agent.status == AgentStatus.RUNNING.value
    assert published.version == "v2.0.0"


@pytest.mark.asyncio
async def test_config_update_still_marks_running_agent_pending() -> None:
    agent = _make_agent(status=AgentStatus.RUNNING.value, model_id=uuid4())
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock(return_value=agent)

    config = AgentConfig(system_prompt="new prompt", tools=["knowledge_retrieval"])
    updated, old_status = await service.update(agent.id, AgentUpdate(config=config))

    assert old_status == AgentStatus.RUNNING.value
    assert agent.status == AgentStatus.PENDING.value
    assert agent.config["system_prompt"] == "new prompt"
    assert updated.status == AgentStatus.PENDING.value


@pytest.mark.asyncio
async def test_pending_agent_still_serves_current_version() -> None:
    """改配置只进入 pending，线上继续跑 current_version，不应被当成不可运行。"""
    agent = _make_agent(status=AgentStatus.PENDING.value)
    version = SimpleNamespace(config={"temperature": 0.3})
    service = AiChatService(db=None)
    service.agent_repo.get_by_id = AsyncMock(return_value=agent)
    service.version_repo.get_by_version = AsyncMock(return_value=version)

    loaded, config = await service._load_agent_config(agent.id)

    assert loaded is agent
    assert config == {"temperature": 0.3}


@pytest.mark.asyncio
async def test_run_allows_pending_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent 测试运行与线上对话同一口径：pending 仍可运行旧版本。"""
    agent = _make_agent(status=AgentStatus.PENDING.value)
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    monkeypatch.setattr(
        "app.modules.ai.chat.service.AiChatService.chat",
        AsyncMock(return_value=SimpleNamespace(reply="ok", model="m")),
    )

    out = await service.run(agent.id, AgentRunRequest(input="hi"), None)

    assert out.reply == "ok"


@pytest.mark.asyncio
async def test_delete_rejects_pending_agent() -> None:
    """pending 仍在线服务旧版本，删除会直接造成线上中断。"""
    agent = _make_agent(status=AgentStatus.PENDING.value)
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)

    with pytest.raises(BizError):
        await service.delete(agent.id)
