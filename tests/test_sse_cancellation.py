"""SSE 取消生命周期测试（阶段 3-C1 / P0）：固化「客户端取消」时的清理与用量归属。

覆盖：
- T1 生成过程中取消：取消传播、`finally` 清理执行、**不产出 `done`**；
- T2 状态分类：任务取消（`CancelledError`）/ 业务异常记 `status=0`，正常完成 / 证据不足拒答记 `status=1`；
- T3 生成器关闭点与终止形态：`meta`（`try` 之外）不触发清理；`delta`（`try` 之内）与
  「挂起在 `try` 内 await 时取消」会触发清理；并为**显式关闭**（`GeneratorExit`）与
  **任务取消**（`CancelledError`）分别断言「异常语义不同、用量归类一致（都 status=0）」。

**能力边界（务必区分，勿据此宣称真实断连已验证）**：
- 本文件用 `asyncio.Task.cancel()` / `agen.aclose()` 直接驱动**当前进程内的生成器**，
  能证明「Python 协程取消传播 + 本模块 `finally` 清理 + 用量归类」；
- 它**不能**证明真实 uvicorn 客户端断连（`http.disconnect`）、ASGI 层行为、`EventSourceResponse`
  心跳，以及真实数据库落库结果 —— 那些需要真实环境。
- `aclose()` 走的是 `GeneratorExit`，与 `cancel()`（`CancelledError`）**不是同一条路径**：
  异常语义不同（前者由解释器消化、调用方无感；后者向调用方抛出），但**用量归类一致**
  （R-D 修复后两者都归入 `FINISH_CANCELLED` → `status=0`），见 T3-d / T3-e。

全部用例使用替身与 monkeypatch，不连接真实 LLM / Qdrant / 数据库。
"""

import asyncio
import time
from contextlib import asynccontextmanager
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessageChunk
from test_grounding import FakeChatLlm

from app.core.config import get_settings
from app.modules.ai.chat import stream as stream_mod
from app.modules.ai.chat.runtime import ChatStreamContext


@pytest.fixture(autouse=True)
def _pin_settings():
    """固定与「取消 / 拒答」相关的开关（不依赖 .env），用例后还原（get_settings 是单例）。"""
    settings = get_settings()
    keys = (
        "rag_grounding_enabled",
        "rag_abstain_enabled",
        "rag_abstain_min_score",
        "rag_query_rewrite_enabled",
    )
    saved = {key: getattr(settings, key) for key in keys}
    settings.rag_grounding_enabled = True
    settings.rag_abstain_enabled = True
    settings.rag_abstain_min_score = 0.35
    settings.rag_query_rewrite_enabled = False  # 取消测试不关心改写，固定分支
    yield
    for key, value in saved.items():
        setattr(settings, key, value)


@pytest.fixture(autouse=True)
def _no_audit_db(monkeypatch: pytest.MonkeyPatch):
    """取消测试只验证清理语义，不连接真实 MySQL 写审计。"""

    async def fake_finish(_payload):
        return True

    monkeypatch.setattr(stream_mod, "finish_turn", fake_finish)
    yield


class SlowChatLlm(FakeChatLlm):
    """可控流式替身：产出 1 段正文后长时间挂起，供「在 `try` 内 await 上取消」命中。"""

    def __init__(self, reply: str = "部分内容", hold: float = 5.0) -> None:
        super().__init__(reply)
        self.hold = hold

    async def astream(self, messages, **kwargs):
        self.calls += 1
        self.seen = [message.content for message in messages]
        yield AIMessageChunk(content=self.reply)
        await asyncio.sleep(self.hold)
        yield AIMessageChunk(content="（不应出现）")  # pragma: no cover


class ExplodingChatLlm(FakeChatLlm):
    """异常替身：复用 `FakeChatLlm` 的计数接口，只让 `astream` 抛错（对照失败归类）。"""

    async def astream(self, messages, **kwargs):
        self.calls += 1
        self.seen = [message.content for message in messages]
        raise RuntimeError("gateway 500")
        yield  # pragma: no cover - 保持异步生成器签名


class CleanupSpy:
    """捕获 `finally` 里的两次旁路落库调用（替换掉真实短会话，不触达数据库）。"""

    def __init__(self) -> None:
        self.save_reply_calls = 0
        self.usage_kwargs: dict | None = None

    async def save_reply(self, *args, **kwargs):
        self.save_reply_calls += 1
        self.saved_args = args
        return None

    async def record_usage(self, ctx, usage, **kwargs):
        self.usage_kwargs = kwargs
        return None

    @property
    def status(self) -> int | None:
        """`_record_usage` 收到的 status（1=成功 / 0=失败）；未落库时为 None。"""
        return None if self.usage_kwargs is None else self.usage_kwargs.get("status")


@asynccontextmanager
async def _patched_cleanup(spy: CleanupSpy):
    """把旁路落库换成 spy（不触达 DB / Redis / 网络）。"""
    with patch.object(stream_mod, "_save_reply", spy.save_reply), patch.object(
        stream_mod, "_record_usage", spy.record_usage
    ):
        yield spy


def _make_ctx(llm, *, config: dict | None = None, conv_id=None) -> ChatStreamContext:
    """构造流式上下文：`conv_id` 非空才会走 `_save_reply` 的落库分支。"""
    return ChatStreamContext(
        agent_id=uuid4(),
        conv_id=conv_id,
        model_code="fake",
        llm=llm,
        config={} if config is None else config,
        history=[],
        user_input="问题",
        started_at=time.perf_counter(),
    )


# ---- T1：生成过程中取消 ----


async def test_cancel_during_generation_runs_cleanup_and_skips_done() -> None:
    """T1：在 `try` 内挂起时取消 —— 取消传播、清理执行、**不产出 `done`**、用量记失败。"""
    spy = CleanupSpy()
    ctx = _make_ctx(SlowChatLlm(), conv_id=uuid4())
    seen: list[str] = []

    async def consume() -> None:
        async for event in stream_mod.stream_chat(ctx):
            seen.append(event.type)

    async with _patched_cleanup(spy):
        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)  # 等第一段 delta 推完（生成器已挂起在 try 内的模型 await 上）
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert seen == ["meta", "delta"], f"取消前的事件序列异常 -> {seen}"
    assert "done" not in seen, "取消路径不得产出 done（对外协议不变）"
    assert spy.save_reply_calls == 1, "已生成的部分内容仍应落库"
    assert spy.usage_kwargs is not None, "用量仍应落库"
    assert spy.status == 0, "P0：取消必须记为失败，而不是成功"


# ---- T2：取消状态分类 ----


async def test_status_is_success_on_normal_completion() -> None:
    """T2-a：正常完成仍记成功（回归保护，勿被取消修复波及）。"""
    spy = CleanupSpy()
    ctx = _make_ctx(FakeChatLlm("好的"), conv_id=uuid4())

    async with _patched_cleanup(spy):
        events = [event async for event in stream_mod.stream_chat(ctx)]

    assert events[-1].type == "done"
    assert events[-1].data.finish_reason == "stop"
    assert spy.status == 1


async def test_status_is_failure_on_business_error() -> None:
    """T2-b：业务异常仍记失败，且仍以 `done`（finishReason=error）收尾。"""
    spy = CleanupSpy()
    ctx = _make_ctx(ExplodingChatLlm(), conv_id=uuid4())

    async with _patched_cleanup(spy):
        events = [event async for event in stream_mod.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "error", "done"]
    assert events[-1].data.finish_reason == "error"
    assert spy.status == 0


async def test_status_is_success_on_abstain(monkeypatch: pytest.MonkeyPatch) -> None:
    """T2-c：证据不足拒答是**正常业务结果**，仍记成功（未被取消修复改写）。"""
    spy = CleanupSpy()
    ctx = _make_ctx(FakeChatLlm(), config={"knowledge_ids": ["kb1"]}, conv_id=uuid4())

    async def empty_retrieve(_config, _query):
        return []

    monkeypatch.setattr(stream_mod, "_retrieve_hits_short_session", empty_retrieve)
    async with _patched_cleanup(spy):
        events = [event async for event in stream_mod.stream_chat(ctx)]

    assert events[-1].data.finish_reason == "abstain"
    assert events[-1].data.usage.model_dump(by_alias=True) == {
        "inputTokens": 0,
        "outputTokens": 0,
        "totalTokens": 0,
    }
    assert spy.status == 1


# ---- T3：生成器关闭点位置 ----


async def test_close_at_meta_yield_does_not_run_cleanup() -> None:
    """T3-a：关闭点落在第 1 帧 `meta`（该 `yield` 位于 `try` **之外**）→ 清理不执行。

    ⚠️ 这不是「取消正在执行的任务」，而是「关闭一个已让出控制权的异步生成器」。
    业务上无害：此刻无正文、无模型调用、无用量，即使执行落库也会被守卫拦掉。
    """
    spy = CleanupSpy()
    async with _patched_cleanup(spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        first = await gen.__anext__()
        assert first.type == "meta"
        await gen.aclose()

    assert spy.save_reply_calls == 0
    assert spy.usage_kwargs is None


async def test_close_at_delta_yield_runs_cleanup() -> None:
    """T3-b：关闭点落在 `try` **之内**的 `delta` 上 → `GeneratorExit` 穿过 `finally`，清理执行。

    实际状态语义：这是「**消费者显式关闭生成器**」（`agen.aclose()`），**不是**「任务取消」——
    取消会向调用方抛出 `CancelledError`，而 `aclose()` 静默返回。
    两条路径的**异常语义不同**，但**用量归类一致**：都归入 `FINISH_CANCELLED` → `status=0`。
    """
    spy = CleanupSpy()
    async with _patched_cleanup(spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        await gen.__anext__()  # meta
        second = await gen.__anext__()
        assert second.type == "delta"
        await gen.aclose()

    assert spy.save_reply_calls == 1, "close 也要落库已生成内容"
    # R-D 修复变更点：修复前 `GeneratorExit` 不匹配 `except asyncio.CancelledError`，
    # finish_reason 保持初值 `stop` → 用量被误记为成功（1）；修复后归入 FINISH_CANCELLED → 0。
    assert spy.status == 0, "显式关闭（GeneratorExit）应记为失败"


async def test_close_at_delta_yield_marks_failure() -> None:
    """T3-d：**显式关闭**路径的专用断言 —— 用量 `status == 0`，且不产出 `done`。

    明确区分：这是「关闭」，不是「取消」—— 调用方不会收到 `CancelledError`，
    `aclose()` 静默收尾（本用例不加 `pytest.raises` 即为隐式断言）。
    """
    spy = CleanupSpy()
    seen: list[str] = []

    async with _patched_cleanup(spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        seen.append((await gen.__anext__()).type)  # meta
        seen.append((await gen.__anext__()).type)  # delta（挂在 try 之内）
        await gen.aclose()  # 静默关闭：无异常抛出

    assert seen == ["meta", "delta"], f"关闭前的事件序列异常 -> {seen}"
    assert "done" not in seen, "显式关闭也不得产出 done（对外协议不变）"
    assert spy.save_reply_calls == 1
    assert spy.status == 0, "显式关闭必须记为失败（修复前为 1）"


async def test_cancel_and_aclose_are_distinct_paths_same_classification() -> None:
    """T3-e：**任务取消**与**显式关闭**是两条不同路径，但用量分类一致。

    断言必须区分两层：
    - 异常语义：任务取消 → 调用方收到 `asyncio.CancelledError`；显式关闭 → 调用方**无异常**；
    - 归类结果：两者都归入 `FINISH_CANCELLED` → `status == 0`。
    """
    # 路径甲：任务取消 → 必须向调用方抛出 CancelledError
    cancel_spy = CleanupSpy()
    async with _patched_cleanup(cancel_spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        await gen.__anext__()  # meta
        await gen.__anext__()  # delta
        pending = asyncio.create_task(gen.__anext__())  # 推进到 try 内 await
        await asyncio.sleep(0.2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await gen.aclose()  # 已因取消终止，此处为幂等收尾

    # 路径乙：显式关闭 → 调用方不得收到任何异常（aclose 静默返回）
    close_spy = CleanupSpy()
    async with _patched_cleanup(close_spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        await gen.__anext__()  # meta
        await gen.__anext__()  # delta
        await gen.aclose()

    assert cancel_spy.save_reply_calls == close_spy.save_reply_calls == 1
    assert cancel_spy.status == 0, "任务取消（CancelledError）→ 失败"
    assert close_spy.status == 0, "显式关闭（GeneratorExit）→ 同样失败（归类一致）"


async def test_cancel_while_awaiting_inside_try_runs_cleanup() -> None:
    """T3-c：生成器挂起在 `try` 内的 await 上时取消 → 清理执行、用量记失败。

    这是最贴近「真实客户端断连」的形态：FastAPI 的 SSE 生产者在 `__anext__` 上被取消时，
    取消点就落在生成器内部的 await 上。
    """
    spy = CleanupSpy()
    async with _patched_cleanup(spy):
        gen = stream_mod.stream_chat(_make_ctx(SlowChatLlm(), conv_id=uuid4()))
        await gen.__anext__()  # meta
        await gen.__anext__()  # delta
        pending = asyncio.create_task(gen.__anext__())  # 推进到 try 内的模型 await（hold）上
        await asyncio.sleep(0.2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await gen.aclose()  # 生成器已因取消终止，此处为幂等收尾

    assert spy.save_reply_calls == 1
    assert spy.status == 0


async def test_cancel_records_cancelled_audit_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """取消时审计终态必须是 cancelled，而不是 success/error。"""
    payloads: list = []

    async def capture(payload):
        payloads.append(payload)
        return True

    monkeypatch.setattr(stream_mod, "finish_turn", capture)
    spy = CleanupSpy()
    async with _patched_cleanup(spy):
        ctx = _make_ctx(SlowChatLlm(), conv_id=uuid4())
        ctx.request_id = "req-cancel"
        ctx.trace_id = "trace-cancel"
        gen = stream_mod.stream_chat(ctx)
        await gen.__anext__()  # meta
        await gen.__anext__()  # delta
        pending = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0.2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await gen.aclose()

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload.request_id == "req-cancel"
    assert payload.status == "cancelled"
    assert payload.finish_reason == "cancelled"
    assert payload.error_code == "CLIENT_CANCELLED"
