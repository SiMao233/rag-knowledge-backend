"""审计管理端接口：权限拆分、列表不返回正文、详情访问日志不阻塞。"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.common.pagination import PageResult
from app.core.database import get_db
from app.core.exceptions import NotFoundError
from app.main import create_app
from app.middleware.authentication import UserContext, get_current_user
from app.modules.ai.audit.api import get_service
from app.modules.ai.audit.schema import (
    ChatAuditDetailOut,
    ChatAuditSummaryOut,
    ChatAuditUsageOut,
)
from app.modules.system.operation_log.service import OperationLogService
from app.modules.system.permission.repository import PermissionRepository

LIST_PATH = "/api/v1/ai/audit/list"
DETAIL_PATH = "/api/v1/ai/audit/{audit_id}"


def _summary() -> ChatAuditSummaryOut:
    return ChatAuditSummaryOut(
        id=uuid4(),
        request_id="req-1",
        trace_id="trace-1",
        attempt=1,
        call_type="chat",
        status="success",
        finish_reason="stop",
        started_at=datetime.now(UTC),
    )


class _FakeAuditService:
    def __init__(self) -> None:
        self.db = object()
        self.missing_id = uuid4()

    async def list_records(self, _query) -> PageResult[ChatAuditSummaryOut]:
        return PageResult(list=[_summary()], total=1, page=1, pageSize=20)

    async def detail(self, audit_id):
        if audit_id == self.missing_id:
            raise NotFoundError("审计记录不存在")
        summary = _summary()
        return ChatAuditDetailOut(
            **summary.model_dump(),
            content_mode="summary",
            usage=ChatAuditUsageOut(input_tokens=3, output_tokens=5, total_tokens=8),
        )


async def _dummy_db():
    yield object()


def _build_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    superuser: bool,
    codes: set[str],
    service: _FakeAuditService,
):
    async def fake_is_superuser(_self, _user_id) -> bool:
        return superuser

    async def fake_codes(_self, _user_id) -> set[str]:
        return codes

    async def fake_operation_log(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(PermissionRepository, "is_superuser", fake_is_superuser)
    monkeypatch.setattr(
        PermissionRepository, "get_user_permission_codes", fake_codes
    )
    monkeypatch.setattr(OperationLogService, "record", fake_operation_log)

    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=uuid4(), username="audit-tester"
    )
    app.dependency_overrides[get_service] = lambda: service
    app.dependency_overrides[get_db] = _dummy_db
    return app


async def test_list_requires_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_app(
        monkeypatch, superuser=False, codes=set(), service=_FakeAuditService()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post(LIST_PATH, json={"page": 1, "pageSize": 20})

    assert response.status_code == 403


async def test_list_permission_does_not_grant_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeAuditService()
    app = _build_app(
        monkeypatch,
        superuser=False,
        codes={"ai:audit:list"},
        service=service,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.get(DETAIL_PATH.format(audit_id=uuid4()))

    assert response.status_code == 403


async def test_list_returns_summary_without_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(
        monkeypatch,
        superuser=True,
        codes=set(),
        service=_FakeAuditService(),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post(LIST_PATH, json={"page": 1, "pageSize": 20})

    assert response.status_code == 200
    item = response.json()["data"]["list"][0]
    assert item["requestId"] == "req-1"
    assert "content" not in item
    assert "steps" not in item


async def test_detail_returns_content_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_app(
        monkeypatch,
        superuser=True,
        codes=set(),
        service=_FakeAuditService(),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.get(DETAIL_PATH.format(audit_id=uuid4()))

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["requestId"] == "req-1"
    assert data["contentMode"] == "summary"
    assert data["usage"]["totalTokens"] == 8


async def test_detail_missing_returns_404(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeAuditService()
    app = _build_app(monkeypatch, superuser=True, codes=set(), service=service)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.get(DETAIL_PATH.format(audit_id=service.missing_id))

    assert response.status_code == 404
