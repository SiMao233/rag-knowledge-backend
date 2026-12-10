"""ai_message.create_time microseconds

Revision ID: f9b0c1d2e3f4
Revises: f8a9b0c1d2e3
Create Date: 2026-12-01 00:00:00.000000

摘要游标依赖同秒内消息的稳定顺序。旧行保持原值（精度补 .000000），
仅新写入消息获得微秒精度；同微秒仍由 id 兜底。
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = "f9b0c1d2e3f4"
down_revision: str | None = "f8a9b0c1d2e3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 修改小数精度在 MySQL 下通常需要重建表，请安排在维护窗口执行
    op.alter_column(
        "ai_message",
        "create_time",
        type_=mysql.DATETIME(fsp=6),
        existing_type=sa.DateTime(),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "ai_message",
        "create_time",
        type_=sa.DateTime(),
        existing_type=mysql.DATETIME(fsp=6),
        existing_nullable=False,
    )
