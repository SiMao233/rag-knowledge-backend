"""HTTP 相关辅助函数。"""

from fastapi import Request


def _first_non_empty_ip(value: str | None) -> str | None:
    if value is None:
        return None
    for item in value.split(","):
        ip = item.strip()
        if ip:
            return ip
    return None


def get_client_ip(request: Request | None) -> str | None:
    """优先读取可信代理头部中的真实客户端 IP，再回退到连接源地址。"""
    if request is None:
        return None

    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        client_ip = _first_non_empty_ip(forwarded_for)
        if client_ip:
            return client_ip

    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        client_ip = _first_non_empty_ip(real_ip)
        if client_ip:
            return client_ip

    if request.client is not None and request.client.host:
        return request.client.host

    return None
