"""add ai_chat_audit table

Revision ID: e7f8a9b0c1d2
Revises: d2e3f4a5b6c7
Create Date: 2026-10-17 00:00:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = "e7f8a9b0c1d2"
down_revision: str | None = "d2e3f4a5b6c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 一轮对话一次执行一条；不建外键，会话/消息删除后仍可追溯
    op.create_table(
        "ai_chat_audit",
        sa.Column("id", sa.Uuid(), nullable=False),
        # 关联标识
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("trace_id", sa.String(length=64), nullable=False),
        sa.Column("client_request_id", sa.String(length=64), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=True),
        sa.Column("user_message_id", sa.Uuid(), nullable=True),
        sa.Column("assistant_message_id", sa.Uuid(), nullable=True),
        sa.Column("usage_record_id", sa.Uuid(), nullable=True),
        # 维度快照（不建 FK）
        sa.Column("agent_id", sa.Uuid(), nullable=True),
        sa.Column("agent_name", sa.String(length=255), nullable=True),
        sa.Column("user_id", sa.Uuid(), nullable=True),
        sa.Column("username", sa.String(length=50), nullable=True),
        sa.Column("organization_id", sa.Uuid(), nullable=True),
        sa.Column("model_instance_id", sa.Uuid(), nullable=True),
        sa.Column("provider_id", sa.Uuid(), nullable=True),
        sa.Column("provider_code", sa.String(length=64), nullable=True),
        sa.Column("model_code", sa.String(length=64), nullable=True),
        sa.Column("call_type", sa.String(length=16), nullable=False),
        # 生命周期
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("finish_reason", sa.String(length=16), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_msg", sa.String(length=1000), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        # 指标
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("ttft_ms", sa.Integer(), nullable=True),
        sa.Column("thinking_ms", sa.Integer(), nullable=True),
        sa.Column("model_call_count", sa.Integer(), nullable=False),
        sa.Column("tool_count", sa.Integer(), nullable=False),
        sa.Column("hit_count", sa.Integer(), nullable=False),
        # 内容与诊断快照（受 AI_AUDIT_CONTENT_MODE 控制）
        sa.Column("content_mode", sa.String(length=16), nullable=False),
        sa.Column("user_input", mysql.MEDIUMTEXT(), nullable=True),
        sa.Column("answer", mysql.MEDIUMTEXT(), nullable=True),
        sa.Column("reasoning", mysql.MEDIUMTEXT(), nullable=True),
        sa.Column("prompt_snapshot", sa.JSON(), nullable=True),
        sa.Column("steps", sa.JSON(), nullable=True),
        # 请求上下文
        sa.Column("ip", sa.String(length=50), nullable=True),
        sa.Column("user_agent", sa.String(length=255), nullable=True),
        sa.Column("create_time", sa.DateTime(), nullable=False),
        sa.Column("update_time", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "trace_id", "attempt", name="uq_ai_chat_audit_trace_attempt"
        ),
    )
    op.create_index("ix_ai_chat_audit_request_id", "ai_chat_audit", ["request_id"])
    op.create_index(
        "ix_ai_chat_audit_client_request_id", "ai_chat_audit", ["client_request_id"]
    )
    op.create_index(
        "ix_ai_chat_audit_conversation_id", "ai_chat_audit", ["conversation_id"]
    )
    op.create_index("ix_ai_chat_audit_agent_id", "ai_chat_audit", ["agent_id"])
    op.create_index("ix_ai_chat_audit_user_id", "ai_chat_audit", ["user_id"])
    op.create_index("ix_ai_chat_audit_organization_id", "ai_chat_audit", ["organization_id"])
    op.create_index("ix_ai_chat_audit_usage_record_id", "ai_chat_audit", ["usage_record_id"])
    op.create_index("ix_ai_chat_audit_started_at", "ai_chat_audit", ["started_at"])
    # 巡检：status='running' 且 started_at 超时
    op.create_index(
        "ix_ai_chat_audit_status_started_at",
        "ai_chat_audit",
        ["status", "started_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_ai_chat_audit_status_started_at", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_started_at", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_usage_record_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_organization_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_user_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_agent_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_conversation_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_client_request_id", table_name="ai_chat_audit")
    op.drop_index("ix_ai_chat_audit_request_id", table_name="ai_chat_audit")
    op.drop_table("ai_chat_audit")
