from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.common.enums import AgentStatus, AgentVersionStatus
from app.modules.agent.management.model import Agent, AgentVersion
from app.modules.agent.management.schema import AgentConfig, AgentPublish, AgentUpdate
from app.modules.agent.management.service import AgentService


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
