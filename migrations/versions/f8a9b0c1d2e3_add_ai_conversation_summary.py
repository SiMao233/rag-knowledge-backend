"""add ai_conversation_summary table

Revision ID: f8a9b0c1d2e3
Revises: e7f8a9b0c1d2
Create Date: 2026-12-01 00:00:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = "f8a9b0c1d2e3"
down_revision: str | None = "e7f8a9b0c1d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 每个 Conversation 一条当前摘要；原始消息不因摘要删除
    op.create_table(
        "ai_conversation_summary",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("summary_content", mysql.MEDIUMTEXT(), nullable=False),
        sa.Column("summary_version", sa.Integer(), nullable=False),
        sa.Column("covered_through_message_id", sa.Uuid(), nullable=True),
        sa.Column("covered_message_count", sa.Integer(), nullable=False),
        sa.Column("summary_token_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("requested_through_message_id", sa.Uuid(), nullable=True),
        sa.Column("lease_owner", sa.String(length=64), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(), nullable=True),
        sa.Column("last_error", sa.String(length=500), nullable=True),
        sa.Column("last_summarized_at", sa.DateTime(), nullable=True),
        sa.Column("create_time", sa.DateTime(), nullable=False),
        sa.Column("update_time", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["ai_conversation.id"],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "conversation_id", name="uq_ai_conversation_summary_conversation"
        ),
    )


def downgrade() -> None:
    op.drop_table("ai_conversation_summary")
