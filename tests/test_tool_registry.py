from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, ToolMessage

from app.common.enums import AgentType, CapabilityCode
from app.main import create_app
from app.middleware.authentication import UserContext, get_current_user
from app.modules.agent.management.schema import AgentConfig
from app.modules.ai.chat.messages import collect_steps_from_messages
from app.modules.ai.chat.runtime import StepCollector
from app.modules.ai.chat.schema import AiStreamToolOut
from app.modules.ai.rag.grounding import has_non_kb_tools
from app.modules.ai.steps import AiStepOut
from app.modules.ai.tooling.api import list_tool_options
from app.modules.ai.tooling.registry import TOOL_REGISTRY, tool_capability
from app.modules.ai.tools import TOOL_FACTORIES, build_tools


def test_build_tools_filters_enabled_registry_entries() -> None:
    tools = build_tools({"tools": ["knowledge_retrieval", "web_search", "unknown_tool"]}, {"n": 0})

    assert [tool.name for tool in tools] == ["knowledge_retrieval", "web_search"]


def test_unknown_tools_are_ignored() -> None:
    tools = build_tools({"tools": ["unknown_tool"]}, {"n": 0})

    assert tools == []


def test_registry_capabilities_are_stable() -> None:
    assert tool_capability("knowledge_retrieval") == CapabilityCode.KNOWLEDGE_RETRIEVAL
    assert tool_capability("web_search") == CapabilityCode.WEB_SEARCH
    assert tool_capability("unknown_tool") is None
    for spec in TOOL_REGISTRY.values():
        assert spec.capability in CapabilityCode
        assert tool_capability(spec.name) == spec.capability


def test_grounding_uses_capability_not_raw_string_diff() -> None:
    assert has_non_kb_tools({"tools": ["knowledge_retrieval"]}) is False
    assert has_non_kb_tools({"tools": ["web_search"]}) is True
    assert has_non_kb_tools({"tools": ["knowledge_retrieval", "web_search"]}) is True


def test_legacy_agent_config_defaults_to_general() -> None:
    cfg = AgentConfig.model_validate({"tools": ["knowledge_retrieval"]})
    assert cfg.agent_type == AgentType.GENERAL
    assert cfg.capabilities == [CapabilityCode.KNOWLEDGE_RETRIEVAL]


def test_agent_type_default_capabilities() -> None:
    general = AgentConfig(agent_type=AgentType.GENERAL)
    assert general.capabilities == [CapabilityCode.KNOWLEDGE_RETRIEVAL]

    analysis = AgentConfig(agent_type=AgentType.DATA_ANALYSIS)
    assert analysis.capabilities == [
        CapabilityCode.KNOWLEDGE_RETRIEVAL,
        CapabilityCode.DATA_ANALYSIS,
        CapabilityCode.VISUALIZATION,
        CapabilityCode.BUSINESS_QUERY,
    ]


def test_valid_capability_extension_is_allowed() -> None:
    cfg = AgentConfig(agent_type=AgentType.GENERAL, capabilities=[CapabilityCode.WEB_SEARCH])
    assert cfg.capabilities == [CapabilityCode.WEB_SEARCH]


def test_invalid_capability_code_is_rejected() -> None:
    with pytest.raises(ValueError):
        AgentConfig.model_validate({"agent_type": "general", "capabilities": ["totally_fake_capability"]})


def test_tool_events_include_registry_capability_metadata() -> None:
    collector = StepCollector()
    running = collector.start(
        "step-1",
        "knowledge_retrieval",
        "tool",
        0,
        capability=tool_capability("knowledge_retrieval"),
    )
    done = collector.finish(
        "step-1",
        "knowledge_retrieval",
        "tool",
        output="done",
        capability=tool_capability("knowledge_retrieval"),
    )

    assert running["capability"] == CapabilityCode.KNOWLEDGE_RETRIEVAL
    assert done["capability"] == CapabilityCode.KNOWLEDGE_RETRIEVAL
    payload = AiStreamToolOut(**done)
    assert payload.capability == CapabilityCode.KNOWLEDGE_RETRIEVAL


# ---- GET /ai/tools/options（工具选择器数据源，仅登录鉴权）----


def test_tool_options_path_is_registered() -> None:
    paths = create_app().openapi()["paths"]

    assert "/api/v1/ai/tools/options" in paths


@pytest.mark.asyncio
async def test_tool_options_payload_matches_registry() -> None:
    resp = await list_tool_options()

    by_name = {item.name: item for item in resp.data}
    assert set(by_name) == set(TOOL_REGISTRY)
    assert by_name["knowledge_retrieval"].available is True
    assert by_name["web_search"].available is False
    assert by_name["web_search"].capability == CapabilityCode.WEB_SEARCH


@pytest.mark.asyncio
async def test_tool_options_requires_login(client: AsyncClient) -> None:
    """未带令牌 → 401（仅登录鉴权，不挂权限码）。"""

    resp = await client.get("/api/v1/ai/tools/options")

    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_tool_options_with_authenticated_user() -> None:
    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=uuid4(), username="admin"
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/api/v1/ai/tools/options")
    app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 200
    assert {item["name"] for item in body["data"]} == set(TOOL_REGISTRY)
    assert all(
        set(item) == {"name", "capability", "description", "available"}
        for item in body["data"]
    )
    # capability 必须序列化为可读字符串，而不是 Python 枚举 repr
    assert {item["capability"] for item in body["data"]} == {
        "knowledge_retrieval",
        "web_search",
        "business_query",
    }


# ---- 同步 / 流式两条路径的 steps 口径一致性 ----


def _tool_messages(name: str, call_id: str = "call-1") -> list:
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": call_id}]),
        ToolMessage(content="tool output", name=name, tool_call_id=call_id),
    ]


def test_sync_and_stream_steps_share_same_capability() -> None:
    """两条路径的 capability 必须同源（`tool_capability`），且都能被出参模型接受。

    - 同步路径：`collect_steps_from_messages` 内部反查注册表；
    - 流式路径：调用点（`chat/stream.py`）反查后传给 `StepCollector`（它只做透传），
      故这里按流式调用点的写法显式传入，验证两条路径取值一致。
    """

    sync_step = collect_steps_from_messages(_tool_messages("knowledge_retrieval"))[0]

    collector = StepCollector()
    collector.start(
        "call-1",
        "knowledge_retrieval",
        "tool",
        0,
        capability=tool_capability("knowledge_retrieval"),
    )
    stream_step = collector.finish(
        "call-1",
        "knowledge_retrieval",
        "tool",
        output="tool output",
        capability=tool_capability("knowledge_retrieval"),
    )

    assert sync_step["capability"] == CapabilityCode.KNOWLEDGE_RETRIEVAL
    assert stream_step["capability"] == sync_step["capability"]
    # capability 必须同时被两条路径的出参模型接受（多键会 TypeError，少键会丢字段）
    assert AiStepOut(**sync_step).capability == CapabilityCode.KNOWLEDGE_RETRIEVAL
    assert AiStreamToolOut(**stream_step).capability == CapabilityCode.KNOWLEDGE_RETRIEVAL


def test_sync_steps_capability_is_none_for_unregistered_tool() -> None:
    """历史 / 未知工具名：capability 为 None（不报错，也不编造能力）。"""

    step = collect_steps_from_messages(_tool_messages("ghost_tool"))[0]

    assert step["capability"] is None
    assert AiStepOut(**step).capability is None


# ---- Registry 一致性守卫（防「双份定义 / 占位工厂」回归）----


def test_registry_keys_match_spec_names() -> None:
    for name, spec in TOOL_REGISTRY.items():
        assert spec.name == name


def test_tool_spec_is_metadata_only() -> None:
    """`ToolSpec` 只描述「是什么」：不得再带 `factory` 字段（实现统一在 TOOL_FACTORIES）。"""

    for spec in TOOL_REGISTRY.values():
        assert not hasattr(spec, "factory")


def test_every_available_tool_has_implementation() -> None:
    """`available=True` 必须有实现；工厂表不得出现「孤儿键」。"""

    available = {name for name, spec in TOOL_REGISTRY.items() if spec.available}

    assert available <= set(TOOL_FACTORIES)
    assert set(TOOL_FACTORIES) <= set(TOOL_REGISTRY)


def test_available_tools_build_real_tools() -> None:
    """回归守卫：`available=True` 的工具必须能构造出真实的 LangChain 工具（非 None）。

    历史 bug：registry 里放 `factory=lambda: None` 占位、再由 `tools.py` 覆盖 →
    只 import registry 的调用方拿到占位工厂，`build_tools` 产出 None。
    """

    available = sorted(name for name, spec in TOOL_REGISTRY.items() if spec.available)
    tools = build_tools({"tools": available}, {"n": 0})

    assert [tool.name for tool in tools] == available
    assert all(callable(getattr(tool, "ainvoke", None)) for tool in tools)


def test_unavailable_tool_is_still_buildable() -> None:
    """`available=False`（占位实现）**仍会被构建**，保持既有运行时行为不变。

    `available` 只是「静态就绪度」元数据（供前端展示 / 选择器标注），
    **不作为** `build_tools` 的过滤开关 —— 否则会静默改变存量 Agent 的运行时行为。
    """

    tools = build_tools({"tools": ["web_search"]}, {"n": 0})

    assert [tool.name for tool in tools] == ["web_search"]


def test_tools_module_does_not_redefine_registry_metadata() -> None:
    """元数据单一来源守卫：`tools.py` 只提供工厂，不得构造 `ToolSpec` 或覆盖 registry。"""

    import inspect

    from app.modules.ai import tools as ai_tools

    source = inspect.getsource(ai_tools)

    assert "ToolSpec(" not in source
    assert "TOOL_REGISTRY.update" not in source
