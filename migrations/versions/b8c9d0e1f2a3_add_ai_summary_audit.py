"""add ai_summary_audit table

Revision ID: b8c9d0e1f2a3
Revises: f9b0c1d2e3f4
Create Date: 2026-12-14 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b8c9d0e1f2a3"
down_revision: str | None = "f9b0c1d2e3f4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 摘要 Worker 每次实际执行的终态审计；无外键，不受会话/Agent 删除影响
    op.create_table(
        "ai_summary_audit",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("usage_record_id", sa.Uuid(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("will_retry", sa.Boolean(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_msg", sa.String(length=1000), nullable=True),
        sa.Column("version_before", sa.Integer(), nullable=True),
        sa.Column("version_after", sa.Integer(), nullable=True),
        sa.Column("covered_through_message_id", sa.Uuid(), nullable=True),
        sa.Column("covered_message_count", sa.Integer(), nullable=True),
        sa.Column("total_covered_message_count", sa.Integer(), nullable=True),
        sa.Column("summary_token_count", sa.Integer(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("degraded", sa.Boolean(), nullable=False),
        sa.Column("planned_batch_count", sa.Integer(), nullable=True),
        sa.Column("completed_batch_count", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("generation_latency_ms", sa.Integer(), nullable=True),
        sa.Column("model_instance_id", sa.Uuid(), nullable=True),
        sa.Column("model_code", sa.String(length=64), nullable=True),
        sa.Column("provider_id", sa.Uuid(), nullable=True),
        sa.Column("provider_code", sa.String(length=64), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("create_time", sa.DateTime(), nullable=False),
        sa.Column("update_time", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", name="uq_ai_summary_audit_run_id"),
    )
    op.create_index("ix_ai_summary_audit_request_id", "ai_summary_audit", ["request_id"])
    op.create_index("ix_ai_summary_audit_conversation_id", "ai_summary_audit", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_ai_summary_audit_conversation_id", table_name="ai_summary_audit")
    op.drop_index("ix_ai_summary_audit_request_id", table_name="ai_summary_audit")
    op.drop_table("ai_summary_audit")
