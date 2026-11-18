"""登录认证的最小回归：密码校验、禁用账号、令牌签发。"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.core.config import get_settings
from app.core.exceptions import UnauthorizedError
from app.core.security import hash_password
from app.modules.iam.schema import LoginRequest
from app.modules.iam.service import IamService
from app.modules.system.user.model import User


@pytest.fixture(autouse=True)
def _long_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "jwt_secret_key", "t" * 32)


def _user(*, status: int = 1) -> User:
    return User(
        id=uuid4(),
        username="u",
        password_hash=hash_password("secret"),
        nickname="U",
        email=None,
        phone=None,
        avatar=None,
        status=status,
        is_superuser=False,
        last_login_ip=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
        roles=[],
    )


def _service(user: User) -> tuple[IamService, AsyncMock]:
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)
    service = IamService(db=None, redis=redis)
    service.repo.get_by_username = AsyncMock(return_value=user)
    service.repo.update_login_info = AsyncMock()
    return service, redis


@pytest.mark.asyncio
async def test_login_issues_tokens() -> None:
    service, redis = _service(_user())

    out = await service.login(LoginRequest(username="u", password="secret"), ip="1.2.3.4")

    assert out.user.username == "u"
    assert out.access_token
    redis.setex.assert_awaited_once()


@pytest.mark.asyncio
async def test_login_rejects_wrong_password() -> None:
    service, _ = _service(_user())

    with pytest.raises(UnauthorizedError):
        await service.login(LoginRequest(username="u", password="wrong"))


@pytest.mark.asyncio
async def test_login_rejects_disabled_user() -> None:
    service, _ = _service(_user(status=0))

    with pytest.raises(UnauthorizedError):
        await service.login(LoginRequest(username="u", password="secret"))
