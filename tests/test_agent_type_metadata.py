"""Agent 类型元数据接口测试（纯常量 + 路由注册，不依赖 MySQL / 模型网关）。

守卫四件事：
1. **注册顺序**：`/agent-types` 是静态路径，必须排在 `/{agent_id}` 之前，否则会被 UUID 路径捕获；
2. **枚举一致性**：每个 `AgentType` 都有展示名与默认能力集，且能力值合法（新增类型漏配即变红）；
3. **出参形状**：`type` / `capabilities` 序列化为可读字符串（不是 Python 枚举 repr）；
4. **鉴权**：未带令牌返回 401。

⚠️ 两个刻意的取舍（实测结论）：
- **不用「无令牌返回 401」守注册顺序**：认证依赖先于路径参数校验执行，路由未注册时同样返回 401，
  该断言不具备判别力；顺序断言改为读 OpenAPI 的 paths 顺序（已实测 == 路由注册顺序）。
- **不做带令牌的 HTTP 200 断言**：本接口挂 `agent:agent:list` 权限码，单元测试里权限依赖会真查库
  （本目录用例不连 MySQL），故出参断言改为直调路由函数（与 `test_tool_registry.py` 同法）。
"""

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.common.enums import (
    AGENT_TYPE_CAPABILITIES,
    AGENT_TYPE_LABELS,
    AgentType,
    CapabilityCode,
)
from app.core.database import get_db
from app.main import create_app
from app.middleware.authentication import UserContext, get_current_user
from app.modules.agent.management.api import list_agent_types
from app.modules.system.permission.repository import PermissionRepository

AGENT_TYPES_PATH = "/api/v1/agent/management/agent-types"
AGENT_DETAIL_PATH = "/api/v1/agent/management/{agent_id}"


# ---- 路由注册与顺序 ----


def test_agent_types_route_is_registered() -> None:
    paths = create_app().openapi()["paths"]

    assert AGENT_TYPES_PATH in paths
    assert "get" in paths[AGENT_TYPES_PATH]


def test_agent_types_route_precedes_uuid_route() -> None:
    """静态路由必须先于 `/{agent_id}` 注册（否则 `agent-types` 会被当作 UUID 解析）。"""
    registered = list(create_app().openapi()["paths"])

    assert registered.index(AGENT_TYPES_PATH) < registered.index(AGENT_DETAIL_PATH)


# ---- 枚举常量一致性 ----


def test_every_agent_type_has_display_label() -> None:
    assert set(AGENT_TYPE_LABELS) == set(AgentType)
    assert all(label.strip() for label in AGENT_TYPE_LABELS.values())


def test_every_agent_type_has_valid_default_capabilities() -> None:
    assert set(AGENT_TYPE_CAPABILITIES) == set(AgentType)
    for agent_type, capabilities in AGENT_TYPE_CAPABILITIES.items():
        assert capabilities, agent_type
        assert all(code in CapabilityCode for code in capabilities)


# ---- 出参形状 ----


async def test_payload_matches_enum_constants() -> None:
    """每个类型的展示名与默认能力集都必须与常量**逐项一致**。"""
    response = await list_agent_types()
    by_type = {item.type: item for item in response.data}

    assert set(by_type) == set(AgentType)
    for agent_type, option in by_type.items():
        assert option.label == AGENT_TYPE_LABELS[agent_type]
        assert option.capabilities == AGENT_TYPE_CAPABILITIES[agent_type]


async def test_payload_serializes_enums_as_readable_strings() -> None:
    """出参 JSON 里必须是可读字符串（前端直接渲染 / 求交），而不是枚举对象。"""
    response = await list_agent_types()
    payload = [item.model_dump(mode="json", by_alias=True) for item in response.data]
    by_type = {item["type"]: item for item in payload}

    assert set(by_type) == {"general", "data_analysis"}
    assert by_type["general"] == {
        "type": "general",
        "label": "通用",
        "capabilities": ["knowledge_retrieval"],
    }
    # 数据分析类型默认含业务查询能力（阶段 1 新增，防回归）
    assert by_type["data_analysis"]["capabilities"] == [
        "knowledge_retrieval",
        "data_analysis",
        "visualization",
        "business_query",
    ]


async def test_route_function_needs_no_database_session() -> None:
    """纯常量映射：路由函数不接收任何会话/服务参数（本阶段不引入 service / repository 层）。"""
    import inspect

    assert not inspect.signature(list_agent_types).parameters


# ---- 鉴权 ----


async def test_agent_types_requires_login(client: AsyncClient) -> None:
    resp = await client.get(AGENT_TYPES_PATH)

    assert resp.status_code == 401


async def test_agent_types_returns_200_through_http_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    """经真实 ASGI 栈验证：静态路由返回 200，而不是被 `/{agent_id}` 当作 UUID 捕获（422）。

    本目录用例不连 MySQL，故替换掉「会真查库」的两处依赖：
    - `get_current_user` 固定返回带 `user_id` 的上下文（权限依赖断言 `user_id` 非空）；
    - `PermissionRepository.is_superuser` 固定为 True（超管直接放行，跳过权限码查询）；
    - `get_db` 给一个空壳会话（本接口不查库，会话只被权限依赖透传）。
    """

    async def _always_superuser(self: object, user_id: object) -> bool:
        return True

    async def _dummy_db():
        yield object()

    monkeypatch.setattr(PermissionRepository, "is_superuser", _always_superuser)
    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=uuid4(), username="agent-type-probe"
    )
    app.dependency_overrides[get_db] = _dummy_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get(AGENT_TYPES_PATH)

    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 200
    assert {item["type"] for item in body["data"]} == {"general", "data_analysis"}
