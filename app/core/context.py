"""请求级关联上下文：request_id / trace_id / client_request_id。

- `request_id`：一次对话请求的业务关联标识（服务端生成，可信）；
- `trace_id`：执行链路标识（第一阶段与 request_id 同值，但独立传递）；
- `client_request_id`：客户端传入的 X-Request-ID，仅用于联调/客服对账，不可信。

通过 ContextVar 传递，保证同一异步请求内的日志与下游调用拿到同一组 ID，
且并发请求之间互不串号。
"""

import re
from contextvars import ContextVar, Token
from dataclasses import dataclass
from uuid import uuid4

# 客户端 ID 只接受安全字符，长度上限与数据库列一致
_CLIENT_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@dataclass(frozen=True)
class RequestContext:
    """请求关联上下文（不可变，避免下游意外修改）。"""

    request_id: str
    trace_id: str
    client_request_id: str | None = None
    ip: str | None = None
    user_agent: str | None = None


_request_context: ContextVar[RequestContext | None] = ContextVar(
    "request_context", default=None
)


def sanitize_client_request_id(value: str | None) -> str | None:
    """清洗客户端 X-Request-ID：格式不合法一律丢弃，绝不用于内部关联。"""
    if not value:
        return None
    candidate = value.strip()
    if not _CLIENT_REQUEST_ID_RE.fullmatch(candidate):
        return None
    return candidate


def new_request_context(
    client_request_id: str | None = None,
    *,
    ip: str | None = None,
    user_agent: str | None = None,
) -> RequestContext:
    """入口层创建上下文：request_id 与 trace_id 第一阶段取同值，但分成两个字段。"""
    request_id = uuid4().hex
    return RequestContext(
        request_id=request_id,
        trace_id=request_id,
        client_request_id=sanitize_client_request_id(client_request_id),
        ip=ip,
        user_agent=user_agent,
    )


def context_with_ids(
    *,
    request_id: str | None,
    trace_id: str | None,
    client_request_id: str | None = None,
    ip: str | None = None,
    user_agent: str | None = None,
) -> RequestContext:
    """用显式 ID 构造上下文（ARQ 等没有 HTTP 中间件的入口使用）。"""
    rid = request_id or uuid4().hex
    return RequestContext(
        request_id=rid,
        trace_id=trace_id or rid,
        client_request_id=sanitize_client_request_id(client_request_id),
        ip=ip,
        user_agent=user_agent,
    )


def current_context() -> RequestContext | None:
    """读取当前请求上下文（不存在时返回 None）。"""
    return _request_context.get()


def set_context(ctx: RequestContext) -> Token[RequestContext | None]:
    """设置当前上下文，返回用于恢复的 token。"""
    return _request_context.set(ctx)


def reset_context(token: Token[RequestContext | None]) -> None:
    """恢复上下文（必须放在 finally 中，避免取消后污染后续任务）。"""
    _request_context.reset(token)
