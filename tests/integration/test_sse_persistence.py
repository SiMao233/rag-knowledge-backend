"""S4：真实 MySQL 落库验证（对应审计项 R-C）。

## 本文件能证明什么 / 不能证明什么

- **能证明**：四条终止路径（正常完成 / 客户端断连 / 模型异常 / 证据不足拒答）下，
  `ai_message` 与 `ai_usage_record` 的**真实落库行数、内容与状态**是否符合项目约定；
  以及「读时派生时间线 == 流式下发时间线」（两路径口径一致）。
- **不能证明**：真实客户端断连链路本身（由 `test_sse_disconnect.py` 在真实 uvicorn 上验证）；
  真实模型网关行为（不测）。

## 依赖替换

**只**替换 `AiChatService._build_llm`（避免真实网关与 token 计费）；
`prepare_chat`（查 Agent / 建会话 / 落 user 消息）、`_save_reply`、`_record_usage`
全部走**真实实现与真实 `AsyncSessionLocal`**。
需要真实 MySQL：通过 `sse_it_db_guard` 夹具强制校验目标库（`SSE_IT_ALLOWED_DB`）。

## 前置数据与清理

每个用例通过 `seed_agent` 自建：1 个临时用户（`username=sse-it-<hex8>`）+ 1 个 Agent
（`code=sse-it-<hex8>`）+ 1 条版本快照；会话由请求链路自行创建。
清理按**精确 WHERE** 删除 `ai_usage_record` → `ai_message` → `ai_conversation` →
`sys_agent_version` → `sys_agent` → `sys_user`；`SSE_IT_CLEANUP=0` 时保留现场。
"""

import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select

from app.common.enums import AgentStatus, AgentVersionStatus
from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, engine
from app.modules.agent.management.model import Agent, AgentVersion
from app.modules.ai.chat import stream as stream_mod
from app.modules.ai.chat.runtime import LlmRuntime
from app.modules.ai.chat.service import AiChatService
from app.modules.ai.model import AiConversation, AiMessage
from app.modules.ai.rag.grounding import abstain_message
from app.modules.ai.steps import AiStepOut, build_timeline
from app.modules.system.user.model import User
from app.modules.usage.model import AiUsageRecord

pytestmark = pytest.mark.sse_integration

VERSION = "sse-it-v1"
# 断连路径的旁路落库发生在连接关闭之后 → 需要一个轮询窗口（与 S3 的清理窗口一致）
PERSIST_DEADLINE = 3.0
POLL_INTERVAL = 0.05


# ---- 假 LLM ----


class ExplodingChatLlm:
    """模型异常替身：`astream` 直接抛错（对照失败归类）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def astream(self, messages, **kwargs):
        self.calls += 1
        raise RuntimeError("sse-it gateway 500")
        yield  # pragma: no cover - 保持异步生成器签名


# ---- 前置数据 ----


@dataclass
class SeededAgent:
    """测试自建的 Agent 三件套（用户 / Agent / 版本）。"""

    user_id: UUID
    username: str
    agent_id: UUID
    agent_code: str


async def _purge(seeds: list[SeededAgent]) -> None:
    """删除测试自建行（精确 WHERE；顺序满足外键依赖，不做无条件 DELETE）。"""
    async with AsyncSessionLocal() as db:
        for seed in seeds:
            conv_ids = list(
                (
                    await db.execute(
                        select(AiConversation.id).where(AiConversation.agent_id == seed.agent_id)
                    )
                ).scalars()
            )
            if conv_ids:
                await db.execute(
                    delete(AiUsageRecord).where(AiUsageRecord.conversation_id.in_(conv_ids))
                )
                await db.execute(delete(AiMessage).where(AiMessage.conversation_id.in_(conv_ids)))
                await db.execute(delete(AiConversation).where(AiConversation.id.in_(conv_ids)))
            # 兜底：请求在预检阶段就失败时不会有会话，但用量/消息仍可能残留（按 agent_id 精确删）
            await db.execute(delete(AiUsageRecord).where(AiUsageRecord.agent_id == seed.agent_id))
            await db.execute(delete(AgentVersion).where(AgentVersion.agent_id == seed.agent_id))
            await db.execute(delete(Agent).where(Agent.id == seed.agent_id))
            await db.execute(delete(User).where(User.id == seed.user_id))
        await db.commit()


@pytest.fixture
async def seed_agent(sse_it_db_guard, sse_it_cleanup: bool):
    """自建临时用户 + Agent + 版本快照，返回 `async (config) -> SeededAgent`。

    `sse_it_db_guard` 保证：目标库必须是显式声明的允许库，否则整个会话拒绝执行。
    """
    created: list[SeededAgent] = []

    async def _seed(config: dict) -> SeededAgent:
        token = uuid4().hex[:8]
        async with AsyncSessionLocal() as db:
            user = User(
                username=f"sse-it-{token}",
                password_hash="sse-it-not-a-real-hash",
                nickname="SSE IT",
                status=1,
                is_superuser=False,
            )
            db.add(user)
            await db.flush()
            agent = Agent(
                name=f"sse-it-{token}",
                code=f"sse-it-{token}",
                description="SSE 集成测试临时 Agent",
                config=config,
                status=AgentStatus.RUNNING.value,
                current_version=VERSION,
                creator_id=user.id,
            )
            db.add(agent)
            await db.flush()
            db.add(
                AgentVersion(
                    agent_id=agent.id,
                    version=VERSION,
                    config=config,
                    changelog="sse-it",
                    status=AgentVersionStatus.PUBLISHED.value,
                )
            )
            await db.commit()
            seed = SeededAgent(
                user_id=user.id,
                username=user.username,
                agent_id=agent.id,
                agent_code=agent.code,
            )
        created.append(seed)
        return seed

    yield _seed

    if not sse_it_cleanup:
        print(f"\n[SSE_IT_CLEANUP=0] 保留测试现场（未删除）：{created}")
        return
    await _purge(created)


# ---- 断言工具 ----


async def _fetch_rows(conv_id: UUID) -> tuple[list[AiMessage], list[AiUsageRecord]]:
    """按会话 ID 精确读取本次请求产生的消息与用量行。"""
    async with AsyncSessionLocal() as db:
        messages = list(
            (
                await db.execute(
                    select(AiMessage)
                    .where(AiMessage.conversation_id == conv_id)
                    .order_by(AiMessage.create_time)
                )
            ).scalars()
        )
        usages = list(
            (
                await db.execute(
                    select(AiUsageRecord).where(AiUsageRecord.conversation_id == conv_id)
                )
            ).scalars()
        )
    return messages, usages


async def _wait_usage(conv_id: UUID) -> tuple[list[AiMessage], list[AiUsageRecord]]:
    """轮询等待旁路落库完成（断连路径下它发生在连接关闭之后）。

    用量是 `finally` 里的**最后一步**，它出现即说明消息落库也已完成。
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + PERSIST_DEADLINE
    while True:
        messages, usages = await _fetch_rows(conv_id)
        if usages or loop.time() >= deadline:
            return messages, usages
        await asyncio.sleep(POLL_INTERVAL)


def _assert_no_leaked_connections() -> None:
    """断言连接池已全部归还（旁路短会话必须关闭干净）。"""
    assert engine.pool.checkedout() == 0, "存在未归还的数据库连接（连接池泄漏）"


def _split(messages: list[AiMessage]) -> tuple[list[AiMessage], list[AiMessage]]:
    """把消息按角色拆成 (user, assistant)。"""
    return (
        [m for m in messages if m.role == "user"],
        [m for m in messages if m.role == "assistant"],
    )


# ---- 夹具 ----


@pytest.fixture
def patch_build_llm(monkeypatch: pytest.MonkeyPatch):
    """只替换 `_build_llm`：`prepare_chat` 与两个落库函数都保持真实实现。"""

    def _install(llm) -> None:
        async def fake_build_llm(self, agent, config, session_id=None) -> LlmRuntime:
            return LlmRuntime(llm=llm, model_code="sse-it-fake")

        monkeypatch.setattr(AiChatService, "_build_llm", fake_build_llm)

    return _install


# ---- 用例 ----


async def test_normal_completion_persists_message_and_success_usage(
    sse_it_app, live_server, sse_it_stream, seed_agent, patch_build_llm, sse_it_llm
) -> None:
    """路径①：正常完成 → `ai_message`（user + assistant 各 1 行）+ usage 1 行 `status=1`。"""
    seed = await seed_agent({"knowledge_ids": [], "tools": []})
    patch_build_llm(sse_it_llm(["你好", "，世界"]))
    base_url = await live_server(sse_it_app(user_id=seed.user_id, username=seed.username))

    events = await sse_it_stream(base_url, {"agentId": str(seed.agent_id), "input": "你好"})
    assert events[-1][0] == "done"

    # 会话由请求链路自建（未传 sessionId）→ 从 meta 事件取回
    conv_id = UUID(events[0][1]["sessionId"])
    assert events[-1][1]["finishReason"] == "stop"

    messages, usages = await _wait_usage(conv_id)
    users, assistants = _split(messages)
    assert len(users) == 1, "user 消息应恰好落库 1 行"
    assert users[0].content == "你好"
    assert len(assistants) == 1, "assistant 消息应恰好落库 1 行（不重复写入）"
    assert assistants[0].content == "你好，世界"
    assert assistants[0].ttft_ms is not None, "有正文 → ttft_ms 必须落库"

    assert len(usages) == 1, "用量应恰好落库 1 行"
    usage = usages[0]
    assert usage.status == 1, "正常完成 → 用量记成功"
    assert usage.agent_id == seed.agent_id
    assert usage.user_id == seed.user_id
    assert usage.username == seed.username
    assert usage.message_id == assistants[0].id, "用量应关联到落库的 assistant 消息"

    _assert_no_leaked_connections()


async def test_client_disconnect_persists_partial_message_and_failure_usage(
    sse_it_app, live_server, sse_it_stream, seed_agent, patch_build_llm, sse_it_llm
) -> None:
    """路径②：客户端中途真实断连 → 已生成的部分内容仍落库，用量记失败（`status=0`）。"""
    seed = await seed_agent({"knowledge_ids": [], "tools": []})
    patch_build_llm(sse_it_llm(["断连前的内容"], hold_after=1))
    base_url = await live_server(sse_it_app(user_id=seed.user_id, username=seed.username))

    # 传 stop_after：读完第 1 个 delta 即返回，HTTP 连接随夹具退出关闭 = 真实断连
    events = await sse_it_stream(
        base_url, {"agentId": str(seed.agent_id), "input": "你好"}, stop_after="delta"
    )
    assert [name for name, _ in events] == ["meta", "delta"], "断连路径不得产出 done"

    conv_id = UUID(events[0][1]["sessionId"])
    messages, usages = await _wait_usage(conv_id)
    users, assistants = _split(messages)
    assert len(users) == 1
    assert len(assistants) == 1, "断连前已推送的正文必须落库"
    assert assistants[0].content == "断连前的内容"

    assert len(usages) == 1, "断连路径也应记录用量，且只一条"
    assert usages[0].status == 0, "客户端断连必须记为失败（不是成功）"
    assert usages[0].message_id == assistants[0].id

    _assert_no_leaked_connections()


async def test_model_error_persists_failure_usage_without_assistant_message(
    sse_it_app, live_server, sse_it_stream, seed_agent, patch_build_llm
) -> None:
    """路径③：模型异常 → `error` + `done`，用量记失败；无正文可落 → 不写 assistant 行。"""
    seed = await seed_agent({"knowledge_ids": [], "tools": []})
    patch_build_llm(ExplodingChatLlm())
    base_url = await live_server(sse_it_app(user_id=seed.user_id, username=seed.username))

    events = await sse_it_stream(base_url, {"agentId": str(seed.agent_id), "input": "你好"})
    assert [name for name, _ in events] == ["meta", "error", "done"]
    assert events[-1][1]["finishReason"] == "error"

    conv_id = UUID(events[0][1]["sessionId"])
    messages, usages = await _wait_usage(conv_id)
    _users, assistants = _split(messages)
    # `_save_reply` 的守卫：无正文、无推理、无步骤 → 不落 assistant 行（业务无害）
    assert assistants == [], "模型异常且无任何产出时不应写 assistant 消息"

    assert len(usages) == 1
    assert usages[0].status == 0, "模型异常必须记为失败"
    assert usages[0].message_id is None, "未落消息时 message_id 应为空"

    _assert_no_leaked_connections()


async def test_abstain_persists_message_and_success_usage(
    sse_it_app, live_server, sse_it_stream, seed_agent, patch_build_llm, sse_it_llm, monkeypatch
) -> None:
    """路径④：证据不足拒答 → 属正常业务结果，用量 `status=1`；并验证「读回 == 流式」口径。"""
    settings = get_settings()
    # 拒答要求严格接地与拒答开关同时开启（本用例局部打开；夹具 teardown 会还原）
    settings.rag_grounding_enabled = True
    settings.rag_abstain_enabled = True
    settings.rag_abstain_min_score = 0.0

    seed = await seed_agent({"knowledge_ids": [str(uuid4())], "tools": []})
    patch_build_llm(sse_it_llm(["不应出现：拒答不调用模型"]))

    async def empty_hits(_config, _query):
        return []

    monkeypatch.setattr(stream_mod, "_retrieve_hits_short_session", empty_hits)
    base_url = await live_server(sse_it_app(user_id=seed.user_id, username=seed.username))

    events = await sse_it_stream(base_url, {"agentId": str(seed.agent_id), "input": "你好"})
    done = events[-1][1]
    assert done["finishReason"] == "abstain"
    assert done["content"] == abstain_message()

    conv_id = UUID(events[0][1]["sessionId"])
    messages, usages = await _wait_usage(conv_id)
    users, assistants = _split(messages)
    assert len(users) == 1
    assert len(assistants) == 1
    assert assistants[0].content == abstain_message()

    assert len(usages) == 1
    assert usages[0].status == 1, "拒答是正常业务结果 → 用量记成功"

    # 口径一致：历史读回按「落库动作 + reasoning」派生的时间线，必须与流式 done.steps 相同
    # （与 `ConversationService.list_messages` 用的是同一个 build_timeline）
    stored = assistants[0]
    derived = [AiStepOut.model_validate(s) for s in build_timeline(stored.steps, stored.reasoning)]
    assert [step.model_dump(by_alias=True) for step in derived] == done["steps"]

    _assert_no_leaked_connections()
