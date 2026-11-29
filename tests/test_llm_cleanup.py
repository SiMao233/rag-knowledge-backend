"""LLM/embedding 客户端复用与生命周期守卫。"""

import time
from uuid import uuid4

from test_grounding import FakeChatLlm

from app.modules.ai.chat import stream as stream_mod
from app.modules.ai.chat.runtime import ChatStreamContext
from app.modules.ai.chat.stream import stream_chat
from app.modules.ai.rag import vector


class _Client:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _LlmWithClient(FakeChatLlm):
    def __init__(self) -> None:
        super().__init__("好的")
        self.root_async_client = _Client()


async def test_stream_chat_does_not_close_shared_llm_client(monkeypatch) -> None:
    """客户端由 langchain_openai 在进程内复用，单次流结束不得关闭。"""
    llm = _LlmWithClient()
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={},
        history=[],
        user_input="问题",
        started_at=time.perf_counter(),
    )

    async def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr(stream_mod, "_record_usage", _noop)
    monkeypatch.setattr(stream_mod, "finish_turn", _noop)

    events = [event async for event in stream_chat(ctx)]

    assert events[-1].type == "done"
    assert llm.root_async_client.closed is False


def test_embeddings_client_is_reused() -> None:
    vector._get_embeddings_client.cache_clear()
    first = vector._get_embeddings_client("m", "k", "http://localhost:1")
    second = vector._get_embeddings_client("m", "k", "http://localhost:1")
    vector._get_embeddings_client.cache_clear()

    assert first is second
