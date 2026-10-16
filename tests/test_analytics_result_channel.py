"""结构化结果通道：`result` 在「tool 事件 → done.steps → 落库 → 历史消息」四处保持一致。

刻意与 `tests/test_grounding.py` 的夹具体系**解耦**：那里的 `FakeAgent.astream` 只回放一个普通
chunk，到不了 `tool(done)` 分支，因此本文件自建 scripted 假 agent（不改既有夹具，零回归风险）。

覆盖四场景：有数据 / 空结果（`rows: []`）/ 截断（`truncated=True`）/ 失败（artifact 空 → 四处均无 result）。
另含 `split_tool_artifact` 的纯函数守卫、`build_timeline` 透传，以及**历史最终响应模型**
（`MessageOut`）的读回与 camelCase 断言（不只验内部 `AiStepOut`）。
"""

import json
import time
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from app.modules.ai.chat import stream as stream_module
from app.modules.ai.chat.messages import RESULT_MAX_BYTES, split_tool_artifact
from app.modules.ai.chat.runtime import ChatStreamContext
from app.modules.ai.conversation.service import ConversationService
from app.modules.ai.model import AiConversation, AiMessage
from app.modules.ai.steps import build_timeline

TOOL_NAME = "business_data_query"
CALL_ID = "call-1"


def _table_result(
    *,
    rows: list[dict[str, Any]] | None = None,
    row_count: int = 2,
    truncated: bool = False,
    limit: int = 20,
) -> dict:
    """形状合法的 table 载荷（键名与工具产出 / 落库 / 读回完全一致，camelCase）。"""
    if rows is None:
        rows = [{"name": "deepseek-v4-flash", "value": 1234567}, {"name": "qwen3-max", "value": 4567}]
    return {
        "kind": "table",
        "source": "ai_usage",
        "metric": {
            "code": "total_tokens",
            "label": "Token 总量",
            "unit": "token",
            "valueType": "int",
            "precision": 0,
        },
        "dimension": {"code": "model", "label": "模型"},
        "query": {
            "timeRange": {
                "label": "2026-10-08 ~ 2026-10-14（Asia/Shanghai）",
                "startDay": "2026-10-08",
                "endDay": "2026-10-14",
            },
            "filters": [],
            "orderBy": {"field": "value", "direction": "desc"},
        },
        "columns": [
            {"key": "name", "label": "模型"},
            {"key": "value", "label": "Token 总量（token）", "unit": "token"},
        ],
        "rows": rows,
        "rowCount": row_count,
        "truncated": truncated,
        "limit": limit,
    }


def _tool_step(done_payload: dict) -> dict:
    """从 `done` 载荷里取工具动作条目（跳过 thinking 片段）。"""
    return next(step for step in done_payload["steps"] if step["kind"] == "tool")


def _series_result(*, chart: str | None = None) -> dict:
    """形状合法的 series 载荷（多指标 × 单维度；键名与工具产出 / 落库 / 读回完全一致）。"""
    payload: dict[str, Any] = {
        "kind": "series",
        "source": "ai_usage",
        "metric": {
            "code": "total_tokens",
            "label": "Token 总量",
            "unit": "token",
            "valueType": "int",
            "precision": 0,
        },
        "dimension": {"code": "day", "label": "日期", "dataType": "date"},
        "query": {
            "timeRange": {
                "label": "2026-10-08 ~ 2026-10-14（Asia/Shanghai）",
                "startDay": "2026-10-08",
                "endDay": "2026-10-14",
            },
            "filters": [],
            "orderBy": {"field": "name", "direction": "asc"},
        },
        "columns": [
            {
                "key": "total_tokens",
                "label": "Token 总量（token）",
                "unit": "token",
                "valueType": "int",
                "precision": 0,
            },
            {
                "key": "total_cost",
                "label": "调用成本（元）",
                "unit": "元",
                "valueType": "decimal",
                "precision": 2,
            },
        ],
        "rows": [
            {
                "name": "2026-10-14",
                "values": {"total_tokens": 300, "total_cost": "12.345600"},
            }
        ],
        "rowCount": 1,
        "truncated": False,
        "limit": 31,
    }
    if chart is not None:
        payload["chart"] = {"type": chart}
    return payload


def _artifact_bytes(artifact: dict) -> int:
    return len(json.dumps(artifact, ensure_ascii=False).encode("utf-8"))


# ---- split_tool_artifact：纯函数守卫 ----


def test_split_keeps_list_as_sources_including_empty() -> None:
    """list → sources：语义与改造前逐字一致（含空列表）。"""
    assert split_tool_artifact([{"index": 1}]) == ([{"index": 1}], None)
    assert split_tool_artifact([]) == ([], None)


def test_split_recognizes_registered_kind_only() -> None:
    """只有 `kind` 已登记的 dict 才算结构化结果——普通字典不得被误判。"""
    payload = _table_result()

    assert split_tool_artifact(payload) == (None, payload)
    assert split_tool_artifact(_series_result()) == (None, _series_result())
    assert split_tool_artifact({}) == (None, None)
    assert split_tool_artifact({"foo": "bar"}) == (None, None)
    assert split_tool_artifact({"kind": "chart"}) == (None, None)
    assert split_tool_artifact(None) == (None, None)
    assert split_tool_artifact("纯文本 artifact") == (None, None)


def test_split_drops_unserializable_result() -> None:
    """混入 Decimal / date 会同时炸 SSE 与落库两个出口 → 提前丢弃 result。"""
    artifact = _table_result()
    artifact["amount"] = Decimal("12.345600")

    assert split_tool_artifact(artifact) == (None, None)


def test_split_drops_oversized_result() -> None:
    artifact = _table_result()
    artifact["blob"] = "x" * (RESULT_MAX_BYTES + 1)

    assert split_tool_artifact(artifact) == (None, None)


def test_split_keeps_result_at_size_boundary() -> None:
    """边界：恰好不超过上限（UTF-8 字节数）时保留。"""
    artifact = _table_result(rows=[])
    artifact["blob"] = ""
    padding = RESULT_MAX_BYTES - _artifact_bytes(artifact)
    artifact["blob"] = "x" * padding

    assert _artifact_bytes(artifact) == RESULT_MAX_BYTES
    assert split_tool_artifact(artifact)[1] is not None


def test_split_measures_utf8_bytes_not_characters() -> None:
    """守卫按 **UTF-8 字节数**度量：中文（3 字节/字）不能按字符数蒙混过关。"""
    artifact = {"kind": "table", "blob": "中" * (RESULT_MAX_BYTES // 2)}

    assert len(artifact["blob"]) < RESULT_MAX_BYTES  # 字符数没超
    assert _artifact_bytes(artifact) > RESULT_MAX_BYTES  # 字节数超了
    assert split_tool_artifact(artifact) == (None, None)


# ---- build_timeline：透传 ----


def test_build_timeline_passes_result_through() -> None:
    payload = _table_result()
    steps = [
        {
            "step_id": CALL_ID,
            "kind": "tool",
            "name": TOOL_NAME,
            "status": "done",
            "output": "摘要",
            "cost_ms": 12,
            "reasoning_offset": 0,
            "sources": None,
            "result": payload,
        }
    ]

    timeline = build_timeline(steps, "")

    assert timeline[0]["result"] == payload


# ---- 流式贯通：tool 事件 → done.steps → 落库 ----


class _ScriptedAgent:
    """`create_agent` 替身：按脚本产出「工具调用 → 工具结果 → 正文」三段。"""

    def __init__(self, *, artifact: Any, reply: str = "完成") -> None:
        self.artifact = artifact
        self.reply = reply

    async def astream(self, inputs: Any, **kwargs: Any):
        yield (
            SimpleNamespace(
                content="",
                tool_call_chunks=[{"name": TOOL_NAME, "id": CALL_ID}],
                usage_metadata=None,
                additional_kwargs={},
            ),
            {},
        )
        yield (
            ToolMessage(
                content="工具返回文本",
                name=TOOL_NAME,
                tool_call_id=CALL_ID,
                artifact=self.artifact,
            ),
            {},
        )
        yield (
            SimpleNamespace(
                content=self.reply,
                tool_call_chunks=None,
                usage_metadata=None,
                additional_kwargs={},
            ),
            {},
        )


@pytest.fixture
def run_tool_stream(monkeypatch: pytest.MonkeyPatch):
    """跑一次「工具模式」流式对话：返回 (事件列表, 收尾落库的 steps 列表)。"""
    saved: list[list[dict] | None] = []

    async def _save_reply(
        conv_id: Any,
        reply: str,
        reasoning: str = "",
        thinking_ms: int | None = None,
        ttft_ms: int | None = None,
        steps: list[dict] | None = None,
    ) -> Any:
        saved.append(steps)
        return uuid4()

    async def _noop(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(stream_module, "_save_reply", _save_reply)
    monkeypatch.setattr(stream_module, "_record_usage", _noop)

    async def _run(artifact: Any) -> list:
        monkeypatch.setattr(
            "langchain.agents.create_agent",
            lambda model, tools, system_prompt=None, **kwargs: _ScriptedAgent(artifact=artifact),
        )
        ctx = ChatStreamContext(
            agent_id=uuid4(),
            conv_id=None,
            model_code="fake",
            llm=object(),  # create_agent 已被替换，模型对象不参与
            config={"tools": [TOOL_NAME], "system_prompt": "s"},
            history=[],
            user_input="最近 7 天各模型的 token 用量",
            started_at=time.perf_counter(),
        )
        return [event async for event in stream_module.stream_chat(ctx)]

    return _run, saved


async def test_result_flows_through_event_steps_and_storage(run_tool_stream) -> None:
    run, saved = run_tool_stream
    payload = _table_result()

    events = await run(payload)

    # 事件名 / 顺序 / 次数不变（running + done 两帧），result 只在 done 帧出现
    assert [event.type for event in events] == ["meta", "tool", "tool", "delta", "done"]
    running, tool_done = events[1].data, events[2].data
    assert running.status == "running"
    assert running.result is None
    assert tool_done.status == "done"
    assert tool_done.result == payload
    assert tool_done.name == TOOL_NAME

    # done.steps 与落库 steps 都是同一份 result
    assert _tool_step(events[-1].data.model_dump(by_alias=True))["result"] == payload
    assert saved and saved[0]
    stored = next(step for step in saved[0] if step["name"] == TOOL_NAME)
    assert stored["result"] == payload


async def test_empty_result_still_carries_table_result(run_tool_stream) -> None:
    run, _saved = run_tool_stream
    payload = _table_result(rows=[], row_count=0)

    events = await run(payload)

    tool_result = _tool_step(events[-1].data.model_dump(by_alias=True))["result"]
    assert tool_result["rows"] == []
    assert tool_result["rowCount"] == 0
    assert tool_result["truncated"] is False


async def test_truncated_result_flags_row_count_and_truncated(run_tool_stream) -> None:
    run, saved = run_tool_stream
    payload = _table_result(truncated=True, row_count=2, limit=2)

    events = await run(payload)

    tool_result = _tool_step(events[-1].data.model_dump(by_alias=True))["result"]
    assert tool_result["truncated"] is True
    assert tool_result["rowCount"] == tool_result["limit"] == 2
    assert next(step for step in saved[0] if step["name"] == TOOL_NAME)["result"] == payload


async def test_failed_tool_has_no_result_anywhere(run_tool_stream) -> None:
    """失败路径（artifact 空 dict）：四处均无 result，文本与工具状态不变。"""
    run, saved = run_tool_stream

    events = await run({})

    assert [event.type for event in events] == ["meta", "tool", "tool", "delta", "done"]
    tool_done = events[2].data
    assert tool_done.result is None
    assert tool_done.output == "工具返回文本"  # 状态与摘要不变
    assert _tool_step(events[-1].data.model_dump(by_alias=True))["result"] is None
    assert next(step for step in saved[0] if step["name"] == TOOL_NAME)["result"] is None


async def test_series_result_and_chart_flow_through_every_layer(run_tool_stream) -> None:
    """`kind=series` + 顶层 `chart` 在四处**逐字一致**（含数值类型与全部字段）。"""
    run, saved = run_tool_stream
    payload = _series_result(chart="line")

    events = await run(payload)

    assert [event.type for event in events] == ["meta", "tool", "tool", "delta", "done"]
    assert events[1].data.result is None  # running 帧恒无结果
    assert events[2].data.result == payload

    done_steps = _tool_step(events[-1].data.model_dump(by_alias=True))["result"]
    stored = next(step for step in saved[0] if step["name"] == TOOL_NAME)["result"]
    assert done_steps == payload
    assert stored == payload

    # 逐字段比对（不只看整体相等：数值类型 / 缺省键都要一致）
    for snapshot in (events[2].data.result, done_steps, stored):
        assert snapshot["kind"] == "series"
        assert snapshot["chart"] == {"type": "line"}
        assert snapshot["dimension"]["dataType"] == "date"
        assert [column["key"] for column in snapshot["columns"]] == ["total_tokens", "total_cost"]
        assert snapshot["rows"][0]["values"]["total_cost"] == "12.345600"  # 金额是字符串
        assert isinstance(snapshot["rows"][0]["values"]["total_tokens"], int)
        assert snapshot["rowCount"] == 1
        assert snapshot["limit"] == 31


async def test_series_result_without_chart_has_no_chart_key_anywhere(run_tool_stream) -> None:
    """未给建议时**每一层都不存在 `chart` 键**（不得落成 `"chart": null`）。"""
    run, saved = run_tool_stream
    payload = _series_result()  # 无 chart
    assert "chart" not in payload

    events = await run(payload)

    done_payload = events[-1].data.model_dump(by_alias=True)
    stored = next(step for step in saved[0] if step["name"] == TOOL_NAME)
    for rendered in (
        json.dumps(events[2].data.model_dump(by_alias=True), ensure_ascii=False),
        json.dumps(done_payload, ensure_ascii=False),
        json.dumps(stored, ensure_ascii=False),
    ):
        assert "chart" not in rendered
    assert _tool_step(done_payload)["result"] == payload


async def test_oversized_series_result_is_dropped_without_breaking_the_stream(
    run_tool_stream,
) -> None:
    """载荷超限时只丢结构化结果：文本、工具状态、事件顺序与落库步骤都不受影响。"""
    run, saved = run_tool_stream
    payload = _series_result()
    payload["rows"][0]["values"]["blob"] = "x" * (RESULT_MAX_BYTES + 1)

    events = await run(payload)

    assert [event.type for event in events] == ["meta", "tool", "tool", "delta", "done"]
    tool_done = events[2].data
    assert tool_done.result is None
    assert tool_done.output == "工具返回文本"
    assert _tool_step(events[-1].data.model_dump(by_alias=True))["result"] is None
    assert next(step for step in saved[0] if step["name"] == TOOL_NAME)["result"] is None


# ---- 历史最终响应模型（MessageOut）----


def _assistant_message(conv_id: Any, *, steps: list[dict] | None) -> AiMessage:
    now = datetime.now(UTC)
    return AiMessage(
        id=uuid4(),
        conversation_id=conv_id,
        role="assistant",
        content="答",
        reasoning=None,
        steps=steps,
        thinking_ms=None,
        ttft_ms=None,
        create_time=now,
        update_time=now,
    )


async def test_history_final_response_model_reads_result_back() -> None:
    """走真实 `ConversationService.list_messages`，断言**最终响应模型** `MessageOut` 的读回形状。"""
    service = ConversationService(db=None)
    user_id = uuid4()
    payload = _table_result()
    conv = AiConversation(
        id=uuid4(), agent_id=uuid4(), user_id=user_id, title="会话", status="active"
    )
    message = _assistant_message(
        conv.id,
        steps=[
            {
                "step_id": CALL_ID,
                "kind": "tool",
                "name": TOOL_NAME,
                "capability": "business_query",
                "status": "done",
                "output": "摘要",
                "cost_ms": 12,
                "reasoning_offset": 0,
                "sources": None,
                "result": payload,
            }
        ],
    )
    service.conv_repo.get_by_id = AsyncMock(return_value=conv)
    service.msg_repo.list_by_conversation = AsyncMock(return_value=[message])

    out = await service.list_messages(conv.id, user_id)

    # 内部模型层：原样读回
    assert out[0].steps[0].result == payload
    # 最终出参层（wire 形态）：result 逐字一致，且外层字段保持 camelCase
    wire = out[0].model_dump(by_alias=True, mode="json")
    step = wire["steps"][0]
    assert step["result"] == payload
    assert {"stepId", "costMs", "reasoningOffset", "result"} <= set(step)
    assert step["result"]["rowCount"] == payload["rowCount"]
    assert (
        step["result"]["query"]["timeRange"]["startDay"]
        == payload["query"]["timeRange"]["startDay"]
    )
    assert step["result"]["source"] == "ai_usage"
    assert step["result"]["metric"]["valueType"] == "int"


async def test_history_without_result_reads_back_none() -> None:
    """老数据（无 result 键）必须能正常读回，值为 null，不报错。"""
    service = ConversationService(db=None)
    user_id = uuid4()
    conv = AiConversation(
        id=uuid4(), agent_id=uuid4(), user_id=user_id, title="会话", status="active"
    )
    message = _assistant_message(
        conv.id,
        steps=[
            {
                "step_id": CALL_ID,
                "kind": "retrieval",
                "name": "knowledge_retrieval",
                "status": "done",
                "output": "命中 1 条参考资料",
                "reasoning_offset": 0,
                "sources": [{"index": 1, "document_name": "员工手册.txt", "content": "片段"}],
            }
        ],
    )
    service.conv_repo.get_by_id = AsyncMock(return_value=conv)
    service.msg_repo.list_by_conversation = AsyncMock(return_value=[message])

    out = await service.list_messages(conv.id, user_id)

    assert out[0].steps[0].result is None
    assert out[0].model_dump(by_alias=True, mode="json")["steps"][0]["result"] is None
