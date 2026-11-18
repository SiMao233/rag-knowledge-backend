"""用户管理的关键防回归：部分更新不覆盖未提交字段，超管只能由超管管理。"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.exceptions import PermissionDeniedError
from app.middleware.authentication import UserContext
from app.modules.system.permission.repository import PermissionRepository
from app.modules.system.user.model import User
from app.modules.system.user.schema import UserCreate, UserResetPassword, UserUpdate
from app.modules.system.user.service import UserService


def _user(*, status: int = 0, is_superuser: bool = False) -> User:
    return User(
        id=uuid4(),
        username="u",
        password_hash="x",
        nickname="old",
        email="old@example.com",
        phone="1",
        avatar=None,
        status=status,
        is_superuser=is_superuser,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
        roles=[],
    )


def _operator() -> UserContext:
    return UserContext(user_id=uuid4(), username="op")


def test_email_must_be_valid() -> None:
    with pytest.raises(ValidationError):
        UserCreate(username="u", password="123456", email="not-an-email")
    with pytest.raises(ValidationError):
        UserUpdate(email="not-an-email")
    assert str(UserCreate(username="u", password="123456", email="a@example.com").email) == "a@example.com"


@pytest.mark.asyncio
async def test_partial_update_does_not_touch_unset_fields() -> None:
    """只传 nickname 时，status / is_superuser / email 都不能被默认值覆盖。"""
    user = _user(status=0, is_superuser=False)
    service = UserService(db=None, redis=None)
    service.repo.get_by_id = AsyncMock(return_value=user)
    service.repo.update = AsyncMock(return_value=user)

    out = await service.update(user.id, UserUpdate(nickname="new"))

    assert out.nickname == "new"
    assert user.status == 0
    assert user.is_superuser is False
    assert user.email == "old@example.com"


@pytest.mark.asyncio
async def test_non_superuser_cannot_create_superuser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = UserService(db=None, redis=None)
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))

    with pytest.raises(PermissionDeniedError):
        await service.create(
            UserCreate(username="new", password="123456", is_superuser=True),
            _operator(),
        )


@pytest.mark.asyncio
async def test_non_superuser_cannot_promote_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = _user()
    service = UserService(db=None, redis=None)
    service.repo.get_by_id = AsyncMock(return_value=user)
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))

    with pytest.raises(PermissionDeniedError):
        await service.update(user.id, UserUpdate(is_superuser=True), _operator())


@pytest.mark.asyncio
async def test_non_superuser_cannot_assign_builtin_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """内置角色（如超级管理员）只能由超管分配，否则用户管理员可绕过 is_superuser。"""
    user = _user()
    service = UserService(db=None, redis=None)
    service.repo.get_by_id = AsyncMock(return_value=user)
    service.repo.get_roles_by_ids = AsyncMock(
        return_value=[SimpleNamespace(is_builtin=True)]
    )
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))

    with pytest.raises(PermissionDeniedError):
        await service.update(user.id, UserUpdate(role_ids=[uuid4()]), _operator())


@pytest.mark.asyncio
async def test_non_superuser_cannot_reset_superuser_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = _user(is_superuser=True)
    service = UserService(db=None, redis=None)
    service.repo.get_by_id = AsyncMock(return_value=user)
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))

    with pytest.raises(PermissionDeniedError):
        await service.reset_password(
            UserResetPassword(user_id=user.id, password="newpass"),
            _operator(),
        )


@pytest.mark.asyncio
async def test_superuser_can_promote_user(monkeypatch: pytest.MonkeyPatch) -> None:
    user = _user()
    service = UserService(db=None, redis=None)
    service.repo.get_by_id = AsyncMock(return_value=user)
    service.repo.update = AsyncMock(return_value=user)
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=True))

    out = await service.update(user.id, UserUpdate(is_superuser=True), _operator())

    assert out.is_superuser is True
