"""权限依赖。

接口级权限校验通过 `require_permissions(*codes)` 依赖实现：接口声明所需权限码，
请求进入时校验当前用户是否拥有（超级管理员自动放行），不满足抛 `PermissionDeniedError`(403)。
"""

import json
from typing import Annotated

from fastapi import Depends
from loguru import logger
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.exceptions import PermissionDeniedError
from app.core.redis import get_redis
from app.middleware.authentication import UserContext, get_current_user

# 权限码缓存：命中时不再查库；60s 后自动失效
PERMISSION_CACHE_PREFIX = "iam:perm_codes"
PERMISSION_CACHE_TTL = 60


def require_permissions(*permissions: str):
    """生成一个校验指定权限的 FastAPI 依赖。

    用法::

        @router.post("/create", dependencies=[Depends(require_permissions("system:user:create"))])
        async def create_user(...): ...

    校验逻辑：先经 `get_current_user` 完成认证；超级管理员直接放行；普通用户聚合其
    所有启用角色绑定的权限码（含父链继承，拥有子权限即拥有祖先权限），与所需权限码
    求交集，为空则抛出 `PermissionDeniedError`(403)。
    """

    async def _dependency(
        user: Annotated[UserContext, Depends(get_current_user)],
        db: Annotated[AsyncSession, Depends(get_db)],
        redis: Annotated[Redis, Depends(get_redis)],
    ) -> UserContext:
        # 延迟导入：避免与 app.modules/system/permission/api 的循环依赖
        # （app.modules/__init__ eager 加载 system.api，顶层 import repository 会触发回环）
        from app.modules.system.permission.repository import PermissionRepository

        assert user.user_id is not None  # 认证通过后必有用户 ID
        repo = PermissionRepository(db)
        key = f"{PERMISSION_CACHE_PREFIX}:{user.user_id.hex}"
        # shortcut: 权限缓存 60s，角色/权限变更后最多延迟 60s 生效；要求即时生效时在写路径主动失效
        cached: dict | None = None
        try:
            raw = await redis.get(key)
            if raw:
                cached = json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - Redis 故障时回退数据库
            logger.warning("权限缓存读取失败，回退数据库 err={!r}", exc)

        if cached is None:
            is_super = await repo.is_superuser(user.user_id)
            codes = [] if is_super else sorted(await repo.get_user_permission_codes(user.user_id))
            cached = {"super": is_super, "codes": codes}
            try:
                await redis.setex(key, PERMISSION_CACHE_TTL, json.dumps(cached))
            except Exception as exc:  # noqa: BLE001 - 缓存写失败不影响鉴权
                logger.warning("权限缓存写入失败 err={!r}", exc)

        # 超级管理员自动放行，无需为其配置全部权限
        if cached.get("super"):
            return user
        if not set(cached.get("codes") or ()).intersection(permissions):
            raise PermissionDeniedError("没有操作权限")
        return user

    return _dependency
