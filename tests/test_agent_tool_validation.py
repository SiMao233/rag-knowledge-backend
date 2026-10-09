"""Agent 工具名校验：写侧拒绝未注册工具名，读侧与运行时保持可读 / 可降级。

边界（对应 AGENTS.md 第 14 条与本次改造要求）：
- **写侧拒绝**：create / update 传未注册工具名 → ValidateError(422)，避免前端拼错后
  工具被运行时静默忽略（不生效且无任何提示，排查成本高）；
- **读侧宽松**：历史配置（含已下线 / 拼错的工具名）必须仍能反序列化并返回，
  否则存量 Agent 会直接打不开；
- **运行时不变**：`build_tools` 对未知工具名仍静默跳过（见 tests/test_tool_registry.py）。
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.common.enums import AgentStatus
from app.core.exceptions import ValidateError
from app.modules.agent.management.model import Agent
from app.modules.agent.management.schema import AgentConfig, AgentCreate, AgentUpdate
from app.modules.agent.management.service import AgentService

UNKNOWN_TOOL = "not_registered_tool"
LEGACY_TOOL = "legacy_unknown_tool"


def _make_agent(*, status: str = AgentStatus.RUNNING.value) -> Agent:
    """构造一个「已存在」的 Agent，用于 update 路径。"""

    return Agent(
        id=uuid4(),
        name="demo-agent",
        code="demo-agent",
        description="demo",
        icon_id=None,
        model_id=None,
        organization_id=None,
        config={"system_prompt": "hello", "tools": ["knowledge_retrieval"]},
        status=status,
        current_version="v1.0.0",
        creator_id=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )


def _agent_create(**config_overrides) -> AgentCreate:
    return AgentCreate(
        name="demo-agent",
        code="demo-agent",
        config=AgentConfig(**config_overrides),
    )


@pytest.mark.asyncio
async def test_create_rejects_unknown_tool_name() -> None:
    service = AgentService(db=None)
    service.repo.get_by_code = AsyncMock(return_value=None)
    service.repo.create = AsyncMock()

    with pytest.raises(ValidateError) as exc:
        await service.create(_agent_create(tools=[UNKNOWN_TOOL]), creator_id=None)

    assert UNKNOWN_TOOL in str(exc.value)
    service.repo.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_accepts_registered_tool_names() -> None:
    service = AgentService(db=None)
    service.repo.get_by_code = AsyncMock(return_value=None)

    async def _fake_create(agent: Agent) -> Agent:
        agent.id = uuid4()
        agent.create_time = datetime.now(UTC)
        agent.update_time = datetime.now(UTC)
        return agent

    service.repo.create = AsyncMock(side_effect=_fake_create)

    out = await service.create(
        _agent_create(tools=["knowledge_retrieval", "web_search"]), creator_id=None
    )

    assert out.config.tools == ["knowledge_retrieval", "web_search"]


@pytest.mark.asyncio
async def test_update_rejects_unknown_tool_name() -> None:
    agent = _make_agent()
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock()

    with pytest.raises(ValidateError):
        await service.update(
            agent.id, AgentUpdate(config=AgentConfig(tools=[UNKNOWN_TOOL]))
        )

    # 校验失败不得改写既有配置，也不得触发落库
    assert agent.config["tools"] == ["knowledge_retrieval"]
    service.repo.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_without_config_skips_tool_validation() -> None:
    """不带 config 的更新不得因历史配置里的未知工具名而失败。"""

    agent = _make_agent()
    agent.config = {"system_prompt": "hello", "tools": [LEGACY_TOOL]}
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)
    service.repo.update = AsyncMock(side_effect=lambda item: item)

    out, old_status = await service.update(agent.id, AgentUpdate(name="renamed"))

    assert out.name == "renamed"
    assert old_status == AgentStatus.RUNNING.value


def test_legacy_config_with_unknown_tool_name_stays_readable() -> None:
    """读侧宽松：历史配置含未注册工具名时仍能反序列化。"""

    cfg = AgentConfig.model_validate({"system_prompt": "hi", "tools": [LEGACY_TOOL]})

    assert cfg.tools == [LEGACY_TOOL]


@pytest.mark.asyncio
async def test_get_returns_agent_with_legacy_unknown_tool_name() -> None:
    """读路径（service 层）也必须能返回含历史工具名的 Agent。"""

    agent = _make_agent()
    agent.config = {"system_prompt": "hello", "tools": [LEGACY_TOOL]}
    service = AgentService(db=None)
    service.repo.get_by_id = AsyncMock(return_value=agent)

    out = await service.get(agent.id)

    assert out.config.tools == [LEGACY_TOOL]


def test_empty_tools_config_is_accepted() -> None:
    """空工具列表是合法配置（不触发校验）。"""

    cfg = AgentConfig.model_validate({"tools": []})

    assert cfg.tools == []
