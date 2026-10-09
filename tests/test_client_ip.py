from fastapi import Request

from app.core.http import get_client_ip


def make_request(headers: dict[str, str], client_host: str = "10.0.0.2") -> Request:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (client_host, 1234),
        "server": ("testserver", 80),
    }
    return Request(scope)


def test_get_client_ip_prefers_forwarded_for() -> None:
    request = make_request({"x-forwarded-for": "203.0.113.10, 10.0.0.1", "x-real-ip": "198.51.100.5"})
    assert get_client_ip(request) == "203.0.113.10"


def test_get_client_ip_falls_back_to_real_ip() -> None:
    request = make_request({"x-real-ip": "198.51.100.5"})
    assert get_client_ip(request) == "198.51.100.5"


def test_get_client_ip_uses_client_host_when_no_proxy_headers() -> None:
    request = make_request({})
    assert get_client_ip(request) == "10.0.0.2"
