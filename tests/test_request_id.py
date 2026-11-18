"""请求级关联 ID：入口生成、客户端头不可信、并发隔离。"""

import asyncio
import re

from loguru import logger

from app.core.context import (
    current_context,
    new_request_context,
    reset_context,
    sanitize_client_request_id,
    set_context,
)
from app.middleware.access_log import AccessLogMiddleware

_HEX32 = re.compile(r"^[0-9a-f]{32}$")


async def test_health_generates_trace_headers(client) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    trace_id = response.headers["x-trace-id"]
    assert _HEX32.fullmatch(request_id)
    assert trace_id == request_id


async def test_client_request_id_is_not_trusted(client) -> None:
    response = await client.get("/health", headers={"X-Request-ID": "client-abc_123"})

    request_id = response.headers["x-request-id"]
    assert request_id != "client-abc_123"
    assert _HEX32.fullmatch(request_id)


def test_sanitize_client_request_id() -> None:
    assert sanitize_client_request_id("ok-1.2_3") == "ok-1.2_3"
    assert sanitize_client_request_id("bad id!!") is None
    assert sanitize_client_request_id("a" * 65) is None
    assert sanitize_client_request_id("") is None
    assert sanitize_client_request_id(None) is None


async def test_context_isolation_between_concurrent_tasks() -> None:
    seen: list[tuple[int, str]] = []

    async def worker(index: int) -> None:
        ctx = new_request_context(f"client-{index}")
        token = set_context(ctx)
        try:
            await asyncio.sleep(0)
            current = current_context()
            assert current is not None
            seen.append((index, current.request_id))
        finally:
            reset_context(token)

    await asyncio.gather(*(worker(i) for i in range(20)))

    assert len({request_id for _, request_id in seen}) == 20
    assert current_context() is None


async def test_forwarded_for_does_not_replace_peer_ip() -> None:
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]))

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(_message):
        return None

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": [(b"x-forwarded-for", b"203.0.113.10")],
        "client": ("10.0.0.2", 1234),
        "server": ("testserver", 80),
    }
    try:
        await AccessLogMiddleware(app)(scope, receive, send)
    finally:
        logger.remove(sink_id)

    access_lines = [message for message in messages if "GET / ->" in message]
    assert len(access_lines) == 1
    assert "ip=10.0.0.2" in access_lines[0]
    assert "203.0.113.10" not in access_lines[0]
