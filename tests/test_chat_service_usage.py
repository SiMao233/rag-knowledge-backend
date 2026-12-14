"""同步对话失败也必须写一条 status=0 的用量记录。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.core.exceptions import BizError
from app.modules.ai.chat.service import AiChatService
from app.modules.ai.conversation.service import ChatTurnContext


class _FailingLlm:
    async def ainvoke(self, messages, timeout=None):
        raise RuntimeError("gateway down")


@pytest.mark.asyncio
async def test_sync_chat_failure_records_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    service = AiChatService(db=None)
    agent = SimpleNamespace(name="a", organization_id=None)
    runtime = SimpleNamespace(
        llm=_FailingLlm(),
        model_code="m",
        model_instance_id=None,
        provider_id=None,
        provider_code=None,
        input_price=None,
        output_price=None,
        rewrite_llm=None,
    )
    service._load_agent_config = AsyncMock(
        return_value=(agent, {"tools": [], "knowledge_ids": []})
    )
    service._resolve_conversation = AsyncMock(
        return_value=ChatTurnContext(
            conversation_id=None, history=[], user_message_id=None
        )
    )
    service._build_llm = AsyncMock(return_value=runtime)

    record = AsyncMock()
    monkeypatch.setattr("app.modules.ai.chat.service.persist_usage", record)

    with pytest.raises(BizError):
        await service.chat(uuid4(), "hi")

    record.assert_awaited_once()
    assert record.await_args.kwargs["status"] == 0
    assert record.await_args.kwargs["input_tokens"] == 0
    assert record.await_args.kwargs["latency_ms"] is not None
