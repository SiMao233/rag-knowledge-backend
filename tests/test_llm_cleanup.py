"""LLM/embedding 客户端复用与清理的轻量守卫。"""

import pytest

from app.modules.ai.chat.runtime import close_llm
from app.modules.ai.rag import vector


class _Client:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _Llm:
    def __init__(self) -> None:
        self.root_async_client = _Client()


@pytest.mark.asyncio
async def test_close_llm_closes_underlying_client() -> None:
    llm = _Llm()
    await close_llm(llm)
    assert llm.root_async_client.closed is True


@pytest.mark.asyncio
async def test_close_llm_ignores_missing_client() -> None:
    await close_llm(None)
    await close_llm(object())


def test_embeddings_client_is_reused() -> None:
    vector._get_embeddings_client.cache_clear()
    first = vector._get_embeddings_client("m", "k", "http://localhost:1")
    second = vector._get_embeddings_client("m", "k", "http://localhost:1")
    vector._get_embeddings_client.cache_clear()

    assert first is second
