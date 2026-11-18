"""RBAC 权限依赖：缓存命中、拒绝、超管放行、Redis 故障回退。"""

import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.core.exceptions import PermissionDeniedError
from app.middleware.authentication import UserContext
from app.middleware.permission import require_permissions
from app.modules.system.permission.repository import PermissionRepository


def _user() -> UserContext:
    return UserContext(user_id=uuid4(), username="u")


def _redis(raw=None, exc: Exception | None = None):
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=raw, side_effect=exc)
    return redis


@pytest.mark.asyncio
async def test_permission_cache_hit_skips_database() -> None:
    dependency = require_permissions("system:user:update")
    user = _user()
    redis = _redis(json.dumps({"super": False, "codes": ["system:user:update"]}))
    repo_lookup = AsyncMock(side_effect=AssertionError("缓存命中不应查库"))

    # 缓存命中时不应触碰数据库
    original = PermissionRepository.is_superuser
    PermissionRepository.is_superuser = repo_lookup  # type: ignore[method-assign]
    try:
        assert await dependency(user, None, redis) is user  # type: ignore[arg-type]
    finally:
        PermissionRepository.is_superuser = original  # type: ignore[method-assign]
    redis.setex.assert_not_awaited()


@pytest.mark.asyncio
async def test_permission_denied() -> None:
    dependency = require_permissions("system:user:update")
    redis = _redis(json.dumps({"super": False, "codes": []}))

    with pytest.raises(PermissionDeniedError):
        await dependency(_user(), None, redis)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_superuser_cache_passes() -> None:
    dependency = require_permissions("system:user:update")
    redis = _redis(json.dumps({"super": True, "codes": []}))

    user = _user()
    assert await dependency(user, None, redis) is user  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_cache_miss_writes_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    dependency = require_permissions("system:user:update")
    user = _user()
    redis = _redis(None)
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))
    monkeypatch.setattr(
        PermissionRepository,
        "get_user_permission_codes",
        AsyncMock(return_value={"system:user:update"}),
    )

    assert await dependency(user, None, redis) is user  # type: ignore[arg-type]

    redis.setex.assert_awaited_once()
    value = json.loads(redis.setex.await_args.args[2])
    assert value == {"super": False, "codes": ["system:user:update"]}


@pytest.mark.asyncio
async def test_redis_failure_falls_back_to_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dependency = require_permissions("system:user:update")
    user = _user()
    redis = _redis(exc=RuntimeError("Redis down"))
    monkeypatch.setattr(PermissionRepository, "is_superuser", AsyncMock(return_value=False))
    monkeypatch.setattr(
        PermissionRepository,
        "get_user_permission_codes",
        AsyncMock(return_value={"system:user:update"}),
    )

    assert await dependency(user, None, redis) is user  # type: ignore[arg-type]
