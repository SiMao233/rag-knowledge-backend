"""生产环境默认凭据必须在启动配置阶段就拒绝。"""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_production_rejects_default_secrets() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="production",
            jwt_secret_key="change-me-in-production",
            app_admin_password="Admin@123456",
        )


def test_production_accepts_explicit_secrets() -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="a" * 32,
        app_admin_password="Not@Default123",
    )
    assert settings.app_env == "production"
