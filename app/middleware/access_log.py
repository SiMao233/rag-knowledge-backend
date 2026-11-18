"""访问日志中间件：请求关联上下文 + 每个 HTTP 请求的访问日志。

- 入口层生成服务端权威的 request_id / trace_id（客户端 X-Request-ID 只清洗后存为
  client_request_id，不参与内部关联，避免伪造与串号）；
- 写入 ContextVar，并用 loguru contextualize 让本次请求内的所有日志自动携带 ID；
- 响应头回写 X-Request-ID / X-Trace-ID，便于前端与客服对账。
"""

import time

from loguru import logger
from starlette.datastructures import MutableHeaders
from starlette.requests import Request

from app.core.context import (
    new_request_context,
    reset_context,
    set_context,
)


def _header(scope: dict, name: bytes) -> str | None:
    """从 ASGI scope 读取请求头（不存在时返回 None）。"""
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class AccessLogMiddleware:
    """纯 ASGI 中间件，避免 BaseHTTPMiddleware 对流式响应/后台任务的干扰。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        # 不信任 X-Forwarded-For：无明确可信代理配置时，TCP 对端地址才是可审计来源
        client = scope.get("client")
        client_ip = client[0] if client else None
        ctx = new_request_context(
            _header(scope, b"x-request-id"),
            ip=client_ip,
            user_agent=(request.headers.get("user-agent") or "")[:255] or None,
        )
        token = set_context(ctx)
        # 供 FastAPI Request.state 读取；与 ContextVar 保持同一来源
        state = scope.setdefault("state", {})
        state["request_id"] = ctx.request_id
        state["trace_id"] = ctx.trace_id

        start = time.perf_counter()
        status = {"code": 0}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = ctx.request_id
                headers["X-Trace-ID"] = ctx.trace_id
            await send(message)

        try:
            with logger.contextualize(
                request_id=ctx.request_id,
                trace_id=ctx.trace_id,
                client_request_id=ctx.client_request_id,
            ):
                try:
                    await self.app(scope, receive, send_wrapper)
                finally:
                    duration_ms = (time.perf_counter() - start) * 1000
                    logger.info(
                        "{} {} -> {} ({}ms) ip={} rid={} tid={} crid={}",
                        scope["method"],
                        scope["path"],
                        status["code"],
                        f"{duration_ms:.1f}",
                        ctx.ip or "-",
                        ctx.request_id,
                        ctx.trace_id,
                        ctx.client_request_id or "-",
                    )
        finally:
            # 必须恢复：客户端取消后不能把上下文泄漏给同一 worker 的后续任务
            reset_context(token)
