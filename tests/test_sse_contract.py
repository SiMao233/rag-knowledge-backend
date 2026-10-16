"""SSE 事件协议契约测试（阶段 3-B / Step 3）：把只看一次就丢的审计探针固化为常驻守卫。

契约来源：`MDDoc/AI对话接口文档.md`「三、接口详情 1」的事件协议表 + `chat/schema.py`。
本文件只断言**协议形状**（事件名闭集 / `seq` 连续性 / 字段集冻结 / 两路径与历史读回一致），
业务语义断言（拒答决策、grounding 判定、改写链路）留在 `tests/test_grounding.py`
与 `tests/test_query.py`，避免重复。

不依赖 MySQL / Qdrant / 真实模型网关：
- 事件流复用 `test_grounding` 的替身与 `_run_stream`（`FakeChatLlm` + 假检索 + 旁路落库置空）；
- 字段集与时间线用纯函数（`StepCollector` / `collect_steps_from_messages` / `build_timeline`）。

⚠️ 下面的事件名与字段集是**故意硬编码**的：协议一旦改动，本文件必须变红。
"""

import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_grounding import FakeChatLlm, _config, _hit, _run_stream

from app.core.config import get_settings
from app.modules.ai.chat import stream as stream_module
from app.modules.ai.chat.messages import collect_steps_from_messages
from app.modules.ai.chat.runtime import KNOWLEDGE_TOOL, ChatStreamContext, StepCollector
from app.modules.ai.chat.schema import AiStreamToolOut
from app.modules.ai.steps import AiStepOut, StepKind, build_timeline
from app.modules.ai.tooling.registry import tool_capability

# ---- 协议常量（硬编码锚点）----

EVENT_NAMES = {"meta", "delta", "reasoning", "tool", "error", "done"}
TOOL_KEYS = {
    "seq",
    "stepId",
    "kind",
    "name",
    "capability",
    "status",
    "output",
    "costMs",
    "sources",
    "result",
}
STEP_KEYS = {
    "stepId",
    "kind",
    "status",
    "name",
    "capability",
    "output",
    "costMs",
    "reasoningOffset",
    "sources",
    "result",
    "start",
    "end",
}
DONE_KEYS = {
    "seq",
    "sessionId",
    "content",
    "reasoning",
    "steps",
    "thinkingMs",
    "ttftMs",
    "model",
    "finishReason",
    "usage",
    "grounding",
}
# 动作步骤的**落库形态**（snake_case）：没有 thinking 专用的 start / end
STORED_ACTION_KEYS = {
    "step_id",
    "kind",
    "status",
    "name",
    "capability",
    "output",
    "cost_ms",
    "reasoning_offset",
    "sources",
    "result",
}

SOURCES = [{"index": 1, "document_name": "员工手册.txt", "content": "片段正文"}]


@pytest.fixture(autouse=True)
def _pin_protocol_settings():
    """固定与协议形状相关的开关（不依赖 .env），用例后还原（get_settings 是单例）。"""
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
    settings.rag_query_rewrite_enabled = False  # 契约测试不关心改写，关掉以固定分支
    yield
    for key, value in saved.items():
        setattr(settings, key, value)


class ExplodingLlm(FakeChatLlm):
    """异常替身：复用 `FakeChatLlm` 的计数接口，只让 `astream` 抛错（用于 error 路径）。"""

    async def astream(self, messages, **kwargs):
        self.calls += 1
        self.seen = [getattr(message, "content", "") for message in messages]
        raise RuntimeError("gateway 500")
        yield  # pragma: no cover - 让函数保持异步生成器签名


def _payload(event) -> dict:
    """事件载荷 → wire 形态（camelCase）。"""
    return event.data.model_dump(by_alias=True)


def _timeline_dump(steps: list[dict] | None, reasoning: str) -> list[dict]:
    """把落库动作 + 思考全文派生成时间线，并转成出参形态（与出参链路同一函数）。"""
    return [AiStepOut.model_validate(step).model_dump() for step in build_timeline(steps, reasoning)]


def _assert_envelope(events: list, label: str) -> None:
    """通用信封：事件名闭集 + `seq` 1..N 严格连续 + 首帧 meta + 尾帧 done。"""
    names = [event.type for event in events]
    assert set(names) <= EVENT_NAMES, f"{label}: 出现未登记事件名 {set(names) - EVENT_NAMES}"
    seqs = [event.data.seq for event in events]
    assert seqs == list(range(1, len(events) + 1)), f"{label}: seq 不是 1..N 连续 -> {seqs}"
    assert names[0] == "meta", f"{label}: 首帧不是 meta -> {names[0]}"
    assert names[-1] == "done", f"{label}: 尾帧不是 done -> {names[-1]}"


async def _run_error_path(monkeypatch: pytest.MonkeyPatch) -> list:
    """异常路径：不绑知识库直接进纯 RAG 流，模型在首个增量前抛错。"""

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(stream_module, "_save_reply", noop)
    monkeypatch.setattr(stream_module, "_record_usage", noop)
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=ExplodingLlm(),
        config={},
        history=[],
        user_input="问题",
        started_at=time.perf_counter(),
    )
    return [event async for event in stream_module.stream_chat(ctx)]


# ---- 一、信封：事件名闭集 / seq 连续 / 首尾帧 ----


async def test_envelope_holds_without_knowledge_base(monkeypatch: pytest.MonkeyPatch) -> None:
    events, _llm, _holder = await _run_stream(monkeypatch, hits=[], config={})

    _assert_envelope(events, "纯对话")
    assert [event.type for event in events] == ["meta", "delta", "done"]


async def test_envelope_holds_with_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    events, _llm, _holder = await _run_stream(monkeypatch, hits=[_hit(0.9)], config=_config())

    _assert_envelope(events, "RAG 预检索")
    # 预检索是「后端动作」：running + done 两帧，kind 固定 retrieval
    assert [event.type for event in events] == ["meta", "tool", "tool", "delta", "done"]
    assert {_payload(event)["kind"] for event in events if event.type == "tool"} == {"retrieval"}


async def test_envelope_holds_on_abstain(monkeypatch: pytest.MonkeyPatch) -> None:
    events, llm, _holder = await _run_stream(monkeypatch, hits=[], config=_config())

    _assert_envelope(events, "证据不足拒答")
    done = _payload(events[-1])
    assert done["finishReason"] == "abstain"
    assert done["grounding"]["abstained"] is True
    assert done["usage"] == {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
    assert llm.calls == 0  # 拒答不调用模型：信封与用量都必须自洽


async def test_error_is_not_terminal_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """`error` 之后必须仍推 `done`（否则前端会丢掉 usage / grounding / steps）。"""
    events = await _run_error_path(monkeypatch)

    names = [event.type for event in events]
    assert names == ["meta", "error", "done"], f"error 之后必须仍推 done -> {names}"
    assert [event.data.seq for event in events] == [1, 2, 3]
    assert set(_payload(events[-2])) == {"seq", "code", "message"}
    done = _payload(events[-1])
    assert set(done) == DONE_KEYS  # 错误收尾的 done 也必须字段齐全
    assert done["finishReason"] == "error"


# ---- 二、字段集冻结（Schema 层，不依赖事件流）----


async def test_done_payload_field_set_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """`done` 与 `done.steps[]` 的字段集冻结。"""
    events, _llm, _holder = await _run_stream(monkeypatch, hits=[_hit(0.9)], config=_config())
    done = _payload(events[-1])

    assert set(done) == DONE_KEYS
    assert done["steps"], "有知识库的场景必须产生步骤"
    for step in done["steps"]:
        assert set(step) == STEP_KEYS


def test_step_collector_payloads_match_frozen_field_sets() -> None:
    """`StepCollector` 的两个返回值必须与 `AiStreamToolOut` 字段严格对齐。"""
    collector = StepCollector()
    running = collector.start(
        "s1", KNOWLEDGE_TOOL, StepKind.RETRIEVAL.value, 0, capability=tool_capability(KNOWLEDGE_TOOL)
    )
    done = collector.finish(
        "s1",
        KNOWLEDGE_TOOL,
        StepKind.RETRIEVAL.value,
        "命中 1 条",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )

    # 事件载荷（发号由 `_emit` 统一补上）
    assert set(AiStreamToolOut(seq=1, **running).model_dump(by_alias=True)) == TOOL_KEYS
    assert set(AiStreamToolOut(seq=2, **done).model_dump(by_alias=True)) == TOOL_KEYS
    # 落库形态（多一个 thinking 定位锚点，少一个 seq）
    assert set(collector.steps[0]) == STORED_ACTION_KEYS
    assert running["status"] == "running" and done["status"] == "done"
    assert running["cost_ms"] is None and done["cost_ms"] is not None


def test_timeline_payload_field_set_frozen() -> None:
    """`build_timeline` 的产物（动作 + thinking）字段集冻结，且按 kind 互斥取值。"""
    collector = StepCollector()
    collector.start("s1", KNOWLEDGE_TOOL, StepKind.RETRIEVAL.value, 0, capability=tool_capability(KNOWLEDGE_TOOL))
    collector.finish(
        "s1",
        KNOWLEDGE_TOOL,
        StepKind.RETRIEVAL.value,
        "命中 1 条",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )
    reasoning = "先看资料。\n\n再组织答案。"

    timeline = [AiStepOut.model_validate(step) for step in build_timeline(collector.dump(), reasoning)]

    assert {step.kind for step in timeline} == {"retrieval", "thinking"}
    for step in timeline:
        assert set(step.model_dump(by_alias=True)) == STEP_KEYS

    action = next(step for step in timeline if step.kind == StepKind.RETRIEVAL.value)
    thinking = next(step for step in timeline if step.kind == StepKind.THINKING.value)
    assert (action.start, action.end) == (None, None)
    assert (thinking.capability, thinking.reasoning_offset, thinking.sources) == (None, None, None)
    # 预检索 offset 恒为 0 → 劈不开任何片段：整段思考就是一个区间（不做启发式切分）
    assert (thinking.start, thinking.end) == (0, len(reasoning))


def test_timeline_splits_only_on_inner_action_anchors() -> None:
    """切分只由「落在思考内部的锚点」驱动：无内部锚点整块，有内部锚点才在锚点处劈开。"""
    reasoning = "先看资料。\n\n再组织答案。"

    def thinking_spans(steps: list[dict] | None) -> list[tuple[int | None, int | None]]:
        return [
            (step["start"], step["end"])
            for step in _timeline_dump(steps, reasoning)
            if step["kind"] == StepKind.THINKING.value
        ]

    # ① 动作只发生在思考之前（预检索 offset 恒为 0）→ 思考保持一整块
    collector = StepCollector()
    collector.start(
        "s1", KNOWLEDGE_TOOL, StepKind.RETRIEVAL.value, 0, capability=tool_capability(KNOWLEDGE_TOOL)
    )
    collector.finish(
        "s1",
        KNOWLEDGE_TOOL,
        StepKind.RETRIEVAL.value,
        "命中 1 条",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )

    assert thinking_spans(collector.dump()) == [(0, len(reasoning))], "思考中间没有动作，不得切分"

    # ② 动作落在思考内部（offset=5，紧跟「先看资料。」）→ 在该点劈开，两侧各自去空白
    collector = StepCollector()
    collector.start(
        "call-1", KNOWLEDGE_TOOL, StepKind.TOOL.value, 5, capability=tool_capability(KNOWLEDGE_TOOL)
    )
    collector.finish(
        "call-1",
        KNOWLEDGE_TOOL,
        StepKind.TOOL.value,
        "命中 1 条",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )

    assert thinking_spans(collector.dump()) == [(0, 5), (7, len(reasoning))], "内部锚点必须劈开思考"


async def test_tool_events_field_set_frozen_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """真实事件流里的 `tool` 帧（running / done）也必须满足冻结字段集。"""
    events, _llm, _holder = await _run_stream(monkeypatch, hits=[_hit(0.9)], config=_config())

    tool_payloads = [_payload(event) for event in events if event.type == "tool"]

    assert [payload["status"] for payload in tool_payloads] == ["running", "done"]
    for payload in tool_payloads:
        assert set(payload) == TOOL_KEYS
    running, done = tool_payloads
    assert running["stepId"] == done["stepId"], "stepId 是 running / done 的关联键"
    assert running["costMs"] is None and running["sources"] is None
    assert done["costMs"] is not None and done["sources"], "done 帧必须带结果摘要与来源"


# ---- 三、两路径一致 + 历史读回一致 ----


def test_history_readback_equals_stream_timeline() -> None:
    """落库只存动作；读回时 `build_timeline(动作, reasoning)` 必须与流式 `done.steps` 完全相同。"""
    collector = StepCollector()
    collector.start("s1", KNOWLEDGE_TOOL, StepKind.RETRIEVAL.value, 0, capability=tool_capability(KNOWLEDGE_TOOL))
    collector.finish(
        "s1",
        KNOWLEDGE_TOOL,
        StepKind.RETRIEVAL.value,
        "命中 1 条",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )
    reasoning = "先看资料。\n\n再组织答案。"

    stream_side = _timeline_dump(collector.steps, reasoning)
    readback = _timeline_dump(collector.dump(), reasoning)

    assert readback == stream_side
    assert any(step["kind"] == StepKind.THINKING.value for step in readback), "读回必须保留 thinking 时间线"


def test_stream_and_sync_action_steps_agree() -> None:
    """同一组工具调用：流式（`StepCollector`）与同步（`collect_steps_from_messages`）口径一致。"""
    collector = StepCollector()
    collector.start(
        "call-1", KNOWLEDGE_TOOL, StepKind.TOOL.value, 0, capability=tool_capability(KNOWLEDGE_TOOL)
    )
    collector.finish(
        "call-1",
        KNOWLEDGE_TOOL,
        StepKind.TOOL.value,
        "先看资料",
        SOURCES,
        capability=tool_capability(KNOWLEDGE_TOOL),
    )
    messages = [
        AIMessage(content="", tool_calls=[{"name": KNOWLEDGE_TOOL, "args": {}, "id": "call-1"}]),
        ToolMessage(content="先看资料", name=KNOWLEDGE_TOOL, tool_call_id="call-1", artifact=SOURCES),
    ]

    sync_steps = collect_steps_from_messages(messages)

    assert len(sync_steps) == 1
    assert set(sync_steps[0]) == set(collector.steps[0]) == STORED_ACTION_KEYS
    for key in (
        "step_id",
        "kind",
        "name",
        "capability",
        "status",
        "output",
        "reasoning_offset",
        "sources",
    ):
        assert sync_steps[0][key] == collector.steps[0][key], f"两路径口径不一致：{key}"
    # 非流式拿不到单步耗时：这是既有设计差异，不是协议不一致
    assert sync_steps[0]["cost_ms"] is None
    assert collector.steps[0]["cost_ms"] is not None
