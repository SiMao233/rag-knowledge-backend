"""S3：真实 uvicorn 客户端断连（对应审计项 R-A 与 R-B⑤）。

## 本文件能证明什么 / 不能证明什么

- **能证明**：在真实 TCP + 真实 ASGI/HTTP 栈下，「客户端断开连接 → uvicorn 收到
  `http.disconnect` → Starlette `listen_for_disconnect` → FastAPI SSE 生产者取消 →
  `stream_chat` 生成器收到取消 → `finally` 清理（落库 + 用量）执行」这条链路**真的成立**，
  并给出该路径下的用量归类结果（取消 = 失败）。同时验证模型流被取消（不再继续消费）。
- **不能证明**：真实数据库落库内容（由 `test_sse_persistence.py` 在真实 MySQL 上验证）；
  真实模型网关行为（不测）；15s `: ping` 心跳与 SSE 响应头（R-F 后置）。
  单元级的 `Task.cancel()` / `agen.aclose()` 语义由 `tests/test_sse_cancellation.py` 覆盖，
  与本文件**不可互相替代**。

## 依赖替换（进程内 monkeypatch；服务端与应用同进程，故对服务端同样生效）

- `AiChatService.prepare_chat` → 直接返回构造好的 `ChatStreamContext`（S3 **不触碰数据库**，
  因此不请求 `sse_it_db_guard` 夹具）；
- `stream._save_reply` / `stream._record_usage` → 计数替身（只记事实，不写库）。

环境变量与安全护栏见 `tests/integration/conftest.py` 的模块文档。
"""

import asyncio
import time
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from loguru import logger

from app.modules.ai.chat import stream as stream_mod
from app.modules.ai.chat.runtime import ChatStreamContext
from app.modules.ai.chat.service import AiChatService

pytestmark = pytest.mark.sse_integration

# 假 LLM 的挂起时长：足够长，确保断连发生时生成器正挂在「模型 await」上
HOLD_SECONDS = 5.0
# 断连后等待服务端清理完成的窗口（设计约定 ≤3s；超时即说明生成器被遗弃）
CLEANUP_DEADLINE = 3.0


class CleanupSpy:
    """替换 `stream._save_reply` / `stream._record_usage`：只记录调用事实，不写库。

    两个 `Event` 让用例可以「带超时地等待清理完成」——超时即证明清理**没有**发生
    （对应待验证风险 A-1：生产者被取消时生成器被遗弃）。
    """

    def __init__(self) -> None:
        self.save_reply_calls = 0
        self.usage_kwargs: dict | None = None
        self.save_reply_done = asyncio.Event()
        self.usage_done = asyncio.Event()

    async def save_reply(self, *args, **kwargs):
        """对应真实 `_save_reply`（此处不落库；落库结果由 S4 验证）。"""
        self.save_reply_calls += 1
        self.save_reply_done.set()
        return uuid4()

    async def record_usage(self, ctx, usage, **kwargs):
        """对应真实 `_record_usage`：把 kwargs 留档以便断言 `status`。"""
        self.usage_kwargs = kwargs
        self.usage_done.set()
        return None

    @property
    def status(self) -> int | None:
        """用量状态（1=成功 / 0=失败）；未落库时为 None。"""
        return None if self.usage_kwargs is None else self.usage_kwargs.get("status")


def _log_recorder(messages: list[str]):
    """收集 ERROR 级日志文本（落库失败只记日志、不抛异常 → 只能从日志侧断言）。"""

    def _sink(message: str) -> None:
        messages.append(str(message))

    return _sink


# ---- 夹具 ----


@pytest.fixture
def patch_prepare_chat(monkeypatch: pytest.MonkeyPatch, sse_it_llm):
    """把 `prepare_chat` 换成「直接给出上下文」（全程不触碰数据库），返回所装假 LLM。"""

    def _install(*, chunks: list[str], hold_after: int | None = None):
        llm = sse_it_llm(chunks, hold_after=hold_after, hold=HOLD_SECONDS)

        async def fake_prepare_chat(
            self,
            agent_id: UUID,
            user_input: str,
            user_id: UUID | None = None,
            session_id: UUID | None = None,
        ) -> ChatStreamContext:
            return ChatStreamContext(
                agent_id=agent_id,
                # 无会话：S3 只验证清理**被调用**；真实落库由 S4 用真实会话验证
                conv_id=None,
                model_code="sse-it-fake",
                llm=llm,
                # 不绑知识库、不挂工具 → 直达纯 RAG 分支，避免检索与额外外部依赖
                config={"knowledge_ids": [], "tools": []},
                history=[],
                user_input=user_input,
                started_at=time.perf_counter(),
                user_id=user_id,
                username="sse-it-user",
            )

        monkeypatch.setattr(AiChatService, "prepare_chat", fake_prepare_chat)
        return llm

    return _install


# ---- 用例 ----


async def test_control_full_stream_over_real_http_completes(
    sse_it_app, live_server, sse_it_stream, patch_prepare_chat
) -> None:
    """对照组：真实 HTTP 全量消费 → `meta` → `delta`… → `done`，清理执行且用量记成功。

    没有对照组，「断连后清理仍执行」就无法与「用例本身根本没跑通」区分开。
    """
    patch_prepare_chat(chunks=["你好", "，世界"])
    spy = CleanupSpy()
    base_url = await live_server(sse_it_app())

    with patch.object(stream_mod, "_save_reply", spy.save_reply), patch.object(
        stream_mod, "_record_usage", spy.record_usage
    ):
        events = await sse_it_stream(
            base_url, {"agentId": str(uuid4()), "input": "你好"}
        )

    assert [name for name, _ in events] == ["meta", "delta", "delta", "done"], (
        f"真实 HTTP 下的事件序列异常 -> {[name for name, _ in events]}"
    )
    done = events[-1][1]
    assert done["finishReason"] == "stop"
    assert done["content"] == "你好，世界"
    assert [payload["seq"] for _, payload in events] == [1, 2, 3, 4], "seq 必须 1..N 连续"
    assert spy.save_reply_calls == 1, "正常收尾必须清理一次"
    assert spy.status == 1, "自然耗尽 → 用量记成功"


async def test_client_disconnect_mid_stream_runs_cleanup(
    sse_it_app, live_server, sse_it_stream, patch_prepare_chat
) -> None:
    """R-A 核心：客户端读到第 1 个 `delta` 后真实断开连接。

    断言：
    ① 断连前只收到 `meta` + `delta`（**没有** `done`）；
    ② 断连后 ≤3s 内 `finally` 清理确实执行（否则即为风险 A-1：生成器被遗弃）；
    ③ 取消真的送达生成器内部的模型 await（模型流停止消费）；
    ④ 用量归类 = 失败（`status=0`），不是成功；
    ⑤ 无「落库失败」日志。
    """
    llm = patch_prepare_chat(chunks=["断连前的内容"], hold_after=1)
    spy = CleanupSpy()
    base_url = await live_server(sse_it_app())
    logs: list[str] = []
    sink_id = logger.add(_log_recorder(logs), level="ERROR")

    try:
        with patch.object(stream_mod, "_save_reply", spy.save_reply), patch.object(
            stream_mod, "_record_usage", spy.record_usage
        ):
            # 传 stop_after：读完第 1 个 delta 即返回，HTTP 连接随夹具退出关闭 = 真实断连
            events = await sse_it_stream(
                base_url, {"agentId": str(uuid4()), "input": "你好"}, stop_after="delta"
            )

            assert [name for name, _ in events] == ["meta", "delta"], (
                f"断连前的事件序列异常 -> {[name for name, _ in events]}"
            )

            # ① 清理必须发生（超时即 A-1 成立：生产者取消了、但生成器被遗弃）。
            #    注意：不断言「断连那一刻清理次数为 0」—— 关闭连接与断言之间存在竞态，
            #    「流未自行结束」已由上面的「没有 done」保证。
            await asyncio.wait_for(spy.save_reply_done.wait(), timeout=CLEANUP_DEADLINE)
            await asyncio.wait_for(spy.usage_done.wait(), timeout=CLEANUP_DEADLINE)
            assert spy.save_reply_calls == 1, "断连后应清理一次，且只一次"

            # ② 取消送达了模型 await（模型流不再继续消费）
            assert llm.cancelled_during_hold is True, "断连未能取消生成器内部的模型流"

            # ③ 取消归类为失败
            assert spy.status == 0, "客户端断连必须记为失败，而不是成功"

        # ④ 落库属旁路能力（失败只记日志）→ 必须显式检查日志
        assert not [text for text in logs if "落库失败" in text], f"出现落库失败日志 -> {logs}"
    finally:
        logger.remove(sink_id)
