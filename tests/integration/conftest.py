"""`tests/integration/` 公共夹具：真实 uvicorn 服务、安全护栏与环境变量（阶段 3-C1 / S3–S5）。

本目录下的用例**不参与默认测试集**：需显式 `SSE_IT_ENABLED=1`（并提供 `-m sse_integration`）
才会运行。原因是它们依赖真实 TCP（内嵌 uvicorn），部分用例还依赖真实 MySQL —— 单元测试
无法替代（见 `tests/test_sse_cancellation.py` 的能力边界声明）。

## 安全护栏（任一不满足即**拒绝执行**，不降级为 skip）

| 顺序 | 条件 | 行为 |
|---|---|---|
| ① | `SSE_IT_ENABLED` 未启用 | `skip`（属「未启用」，不是配置错误） |
| ② | `SSE_IT_ALLOWED_DB` 为空 | `pytest.exit("…拒绝执行")` |
| ③ | 当前 `get_settings().db_name` 不在允许清单内 | `pytest.exit("…拒绝执行")` |
| ④ | `SELECT 1` 连接失败 | `pytest.exit("…拒绝执行")` |

②③④ 由 `sse_it_db_guard` 夹具触发，**只有会触碰真实数据库的用例才请求它**：
不碰库的用例（如 S3 的断连链路验证）不请求，否则数据库不可达时会把它一并拒绝掉。
`SSE_IT_ALLOWED_DB` 为**空**时一律拒绝（绝不默认放行）——避免「不知道自己在连哪个库」就写入数据。

## 环境变量

| 变量 | 默认 | 语义 |
|---|---|---|
| `SSE_IT_ENABLED` | 未设 | `1` / `true` / `yes` / `on` 才启用本目录用例 |
| `SSE_IT_ALLOWED_DB` | 空 | 允许读写的库名清单（逗号分隔）；空 → 拒绝执行 |
| `SSE_IT_HTTP_TIMEOUT` | `10` | 单个 HTTP 请求超时（秒） |
| `SSE_IT_STARTUP_TIMEOUT` | `10` | 内嵌 uvicorn 启动等待超时（秒） |
| `SSE_IT_CLEANUP` | `1` | `1`=删测试自建行；`0`=保留现场供人工排查 |
"""

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.routing import APIRoute
from langchain_core.messages import AIMessageChunk
from sqlalchemy import text

from app.core.config import get_settings
from app.main import create_app
from app.middleware.authentication import UserContext, get_current_user

# ---- 环境变量读取 ----


def _env_text(name: str, default: str = "") -> str:
    """读取环境变量并去除首尾空白（未设置时返回默认值）。"""
    return os.environ.get(name, default).strip()


def _enabled(name: str) -> bool:
    """开关型环境变量：只有显式的真值才算启用（默认关闭）。"""
    return _env_text(name).lower() in {"1", "true", "yes", "on"}


def _allowed_db_names() -> list[str]:
    """`SSE_IT_ALLOWED_DB` 允许清单（逗号分隔；为空表示「未配置」）。"""
    raw = _env_text("SSE_IT_ALLOWED_DB")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _timeout(name: str, default: float) -> float:
    """读取超时秒数；非法或非正值一律回退默认，避免 0/负数导致无限等待。"""
    try:
        value = float(_env_text(name))
    except ValueError:
        return default
    return value if value > 0 else default


# ---- 收集期护栏①：未启用则 skip（不静默通过，也不阻塞默认测试集）----


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """未设置 `SSE_IT_ENABLED` 时，把集成用例整批标记为 skip（并说明如何启用）。"""
    if _enabled("SSE_IT_ENABLED"):
        return
    reason = "SSE 集成用例未启用：需设置 SSE_IT_ENABLED=1（并建议加 -m sse_integration）"
    for item in items:
        if item.get_closest_marker("sse_integration") is not None:
            item.add_marker(pytest.mark.skip(reason=reason))


# ---- 超时夹具 ----


@pytest.fixture
def sse_it_http_timeout() -> float:
    """单个 HTTP 请求的超时（秒）——防止用例在断连/取消语义异常时挂死。"""
    return _timeout("SSE_IT_HTTP_TIMEOUT", 10.0)


@pytest.fixture(autouse=True)
async def _dispose_pool_after_test() -> AsyncIterator[None]:
    """每个用例结束后归还全局连接池（沿用 `tests/rag/conftest.py` 的既有范式）。

    `app.core.database.engine` 是**模块级全局**，而 pytest-asyncio 的 loop scope 是
    function（每个用例一个新事件循环）；池里的连接绑定在创建它的 loop 上，不归还的话
    下一个用例会拿到已关闭 loop 的连接，报 `RuntimeError: Event loop is closed`。

    这里用默认的 `close=True`（而非 `tests/rag` 的 `close=False`）：本目录的用例会
    真实 `SELECT 1`，连接必须**在活着的 loop 上真正关闭**；否则延迟到 GC 时才关，
    会抛出无法归因的 `Event loop is closed` 告警。
    """
    yield
    from app.core.database import engine

    await engine.dispose()


# ---- 真实服务夹具 ----


async def _wait_until_started(server: uvicorn.Server, task: asyncio.Task[None]) -> None:
    """轮询 `server.started`；若 `serve()` 提前退出，则把它的异常原样上抛。"""
    while not server.started:
        if task.done():
            task.result()  # 启动期异常（端口占用等）优先暴露
            raise RuntimeError("uvicorn serve() 在 started 之前就退出了")
        await asyncio.sleep(0.02)


@pytest.fixture
async def live_server() -> AsyncIterator[Callable[[Any], Any]]:
    """同进程内嵌**真实 uvicorn**（真实 TCP + 真实 ASGI/HTTP 栈），返回 `start(app) -> base_url`。

    - `port=0`：由系统分配空闲端口，避免与本机其他服务冲突；
    - `lifespan="off"`：应用 `lifespan` 退出时会 `dispose_engine()`，而集成用例
      自己也要复用连接池，统一由测试侧释放更可控；
    - 启动与关闭都带超时：任何一个环节卡住都不会挂死整个会话；
    - 服务端与应用在同一进程，因此测试内的 monkeypatch 对服务端同样生效。
    """
    started: list[tuple[uvicorn.Server, asyncio.Task[None]]] = []
    startup_timeout = _timeout("SSE_IT_STARTUP_TIMEOUT", 10.0)

    async def _start(app: Any) -> str:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="warning")
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve())
        try:
            await asyncio.wait_for(_wait_until_started(server, task), timeout=startup_timeout)
        except BaseException:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
            raise
        started.append((server, task))
        port = server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    yield _start

    for server, _task in started:
        server.should_exit = True
    if started:
        # return_exceptions=True：关闭异常不掩盖用例本身的失败；超时则取消该服务
        await asyncio.gather(
            *(asyncio.wait_for(task, timeout=5.0) for _server, task in started),
            return_exceptions=True,
        )


@pytest.fixture
async def sse_it_db_guard() -> None:
    """护栏②③④：**任何会读写真实数据库的集成用例都必须请求本夹具**。

    设计取向：宁可 `pytest.exit` 终止整个会话，也不允许带着不确定的目标库去写数据。
    S3（断连链路）不触碰数据库，因此不请求它。
    """
    allowed = _allowed_db_names()
    if not allowed:
        pytest.exit(
            "SSE_IT_ALLOWED_DB 未配置，拒绝执行需要数据库的集成测试"
            "（请显式传入允许的库名，如 SSE_IT_ALLOWED_DB=knowledge_db）",
            returncode=2,
        )

    current = get_settings().db_name
    if current not in allowed:
        pytest.exit(
            f"当前数据库 {current!r} 不在 SSE_IT_ALLOWED_DB 允许清单 {allowed} 内，拒绝执行",
            returncode=2,
        )

    # 延迟导入：不碰库的用例（S3）不应因导入而创建/持有连接池
    from app.core.database import AsyncSessionLocal, engine

    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - 任何连接/权限/网络问题都视为「配置错误」
        pytest.exit(f"测试数据库连接失败（{current}）：{exc!r}", returncode=2)
    finally:
        # pytest 每个用例一个新事件循环 → 池里的连接必须归还（否则下个用例 Event loop is closed）
        await engine.dispose()


# ---- 共享夹具：真实应用 / 假 LLM / SSE 读取 / 对话地址（S3、S4 共用）----


@pytest.fixture(autouse=True)
def _pin_rag_switches() -> Iterator[None]:
    """固定 RAG 开关，使用例不受 `.env` 影响（`get_settings()` 是 lru_cache 单例，用完必须还原）。"""
    settings = get_settings()
    keys = (
        "rag_grounding_enabled",
        "rag_abstain_enabled",
        "rag_abstain_min_score",
        "rag_query_rewrite_enabled",
    )
    saved = {key: getattr(settings, key) for key in keys}
    settings.rag_grounding_enabled = False
    settings.rag_abstain_enabled = False
    settings.rag_abstain_min_score = 0.0
    settings.rag_query_rewrite_enabled = False
    yield
    for key, value in saved.items():
        setattr(settings, key, value)


@pytest.fixture
def sse_it_cleanup() -> bool:
    """`SSE_IT_CLEANUP`（默认 `1`）：`1`=删除测试自建行；`0`=保留现场供人工排查。"""
    return _env_text("SSE_IT_CLEANUP", "1").lower() not in {"0", "false", "no", "off"}


class ScriptedChatLlm:
    """按脚本产出正文增量的可控假 LLM（S3 断连、S4 落库共用）。

    `hold_after=N`：产出第 N 个增量后长时间挂起 —— 断连/取消就发生在这一挂起点上，
    用于验证「取消能送达生成器内部的模型 await」。
    只实现 `_stream_rag_mode` 用到的 `astream`，额外入参（`timeout` 等）一律忽略，
    以避免依赖真实网关与真实 token 计费。
    """

    def __init__(
        self,
        chunks: list[str],
        *,
        hold_after: int | None = None,
        hold: float = 5.0,
    ) -> None:
        self.chunks = chunks
        self.hold_after = hold_after
        self.hold = hold
        self.calls = 0
        # 挂起点是否被真正取消（用于断言「模型流随断连一起停止消费」）
        self.cancelled_during_hold = False

    async def astream(self, messages, **kwargs):
        self.calls += 1
        for index, delta in enumerate(self.chunks):
            yield AIMessageChunk(content=delta)
            if self.hold_after is not None and index + 1 == self.hold_after:
                try:
                    await asyncio.sleep(self.hold)
                except asyncio.CancelledError:
                    self.cancelled_during_hold = True
                    raise
                # 未被取消才会走到这里（断连用例中应永不发生）
                return


@pytest.fixture
def sse_it_llm() -> type[ScriptedChatLlm]:
    """假 LLM 类（测试用例自行实例化并注入）。"""
    return ScriptedChatLlm


def _iter_route_dependants(app: FastAPI) -> Iterator[Any]:
    """递归遍历应用内所有 API 路由的依赖树（`Dependant`）。

    FastAPI 0.141 起 `app.include_router()` **不再把子路由扁平化**到 `app.routes`，
    而是留下一层 `_IncludedRouter`（内嵌 `original_router`）—— 只遍历 `app.routes`
    会一个业务路由都拿不到。这里对内嵌路由器递归展开，并兼容「子路由直接挂在
    `router` 属性上」的旧形态。
    """
    seen: set[int] = set()
    stack: list[Any] = list(app.routes)
    while stack:
        route = stack.pop()
        if id(route) in seen:
            continue
        seen.add(id(route))
        if isinstance(route, APIRoute):
            dependant = getattr(route, "dependant", None)
            if dependant is not None:
                yield dependant
            continue
        for attr in ("original_router", "router"):
            nested = getattr(route, attr, None)
            if nested is not None:
                stack.extend(getattr(nested, "routes", None) or [])


def _permission_dependencies(app: FastAPI) -> list:
    """找出应用里所有由 `require_permissions(...)` 生成的权限依赖。

    这些依赖会真的查库（`PermissionRepository.is_superuser`）。集成用例不碰权限逻辑，
    因此在 app 级把它们替换为「直接返回测试用户」。
    """
    found: list = []

    def walk(dependant) -> None:
        for child in dependant.dependencies:
            call = child.call
            if getattr(call, "__qualname__", "").endswith("require_permissions.<locals>._dependency"):
                found.append(call)
            walk(child)

    for dependant in _iter_route_dependants(app):
        walk(dependant)
    return found


def build_app(*, user_id: UUID | None = None, username: str = "sse-it-user") -> FastAPI:
    """真实应用 + 鉴权/权限依赖替换（会话、落库、SSE 链路全部走真实实现）。

    - `user_id`：需要真实落库的用例**必须**传一个已存在于 `sys_user` 的用户 ID，
      否则 `ai_conversation.user_id` 的外键约束会失败（S3 不落库，可留空）；
    - `username`：会作为用量快照写入 `ai_usage_record.username`，故也由调用方指定。

    ⚠️ 覆盖 `get_current_user` 会使 401 场景在本 app 上失效——集成用例不验证鉴权，
    真实鉴权回归由既有 IAM 测试负责。
    """
    app = create_app()
    user = UserContext(user_id=user_id or uuid4(), username=username)
    app.dependency_overrides[get_current_user] = lambda: user
    permissions = _permission_dependencies(app)
    # 硬断言：找不到权限依赖就意味着真实校验会去查库 → 必须显式失败，
    # 而不是静默降级成 403 / 500（FastAPI 内部结构变更时能立刻暴露）。
    assert permissions, "未能在路由依赖树中找到 require_permissions 依赖，FastAPI 实现可能已变更"
    for dependency in permissions:
        app.dependency_overrides[dependency] = lambda: user
    return app


async def read_events(response: httpx.Response, *, stop_after: str | None = None) -> list[tuple[str, dict]]:
    """读取 SSE 帧，返回 `[(事件名, 载荷)]`；`stop_after` 命中即立即返回（模拟客户端断连）。"""
    events: list[tuple[str, dict]] = []
    name: str | None = None
    async for line in response.aiter_lines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((name or "message", json.loads(line.split(":", 1)[1].strip())))
            if stop_after is not None and name == stop_after:
                return events
        # 空行与 `: ping` 注释行忽略
    return events


def chat_url(base_url: str) -> str:
    """拼出 SSE 对话端点地址。"""
    return f"{base_url}{get_settings().app_api_prefix}/ai/chat"


@pytest.fixture
def sse_it_app() -> Callable[..., FastAPI]:
    """真实应用工厂：`sse_it_app(user_id=..., username=...) -> FastAPI`。

    需要落库的用例必须传入已存在的 `sys_user.id`（由 `seed_agent` 提供）。
    """
    return build_app


@pytest.fixture
def sse_it_url() -> Callable[[str], str]:
    """`base_url -> SSE 对话地址`。"""
    return chat_url


@pytest.fixture
def sse_it_read_events() -> Callable[..., Any]:
    """`read_events(response, stop_after=...)`，供用例读取 SSE 帧。"""
    return read_events


@pytest.fixture
def sse_it_stream(sse_it_http_timeout: float) -> Callable[..., Any]:
    """返回 `stream(base_url, payload, *, stop_after=None) -> [(事件名, 载荷)]`。

    整个请求在夹具内部完成：返回时 `httpx.AsyncClient` 与响应都已退出上下文，
    即**连接已真实关闭** —— 传 `stop_after` 就等同于「客户端断连」，
    这正是断连用例与全量消费用例唯一的区别。
    """

    async def _stream(
        base_url: str, payload: dict, *, stop_after: str | None = None
    ) -> list[tuple[str, dict]]:
        async with httpx.AsyncClient(timeout=sse_it_http_timeout) as client, client.stream(
            "POST",
            chat_url(base_url),
            json=payload,
            headers={"Authorization": "Bearer sse-it"},
        ) as response:
            assert response.status_code == 200, f"SSE 端点应返回 200，实际 {response.status_code}"
            assert response.headers["content-type"].startswith("text/event-stream")
            return await read_events(response, stop_after=stop_after)

    return _stream
