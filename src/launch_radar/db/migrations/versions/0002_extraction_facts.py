"""What `extractions` needs to be read without the raw video, and one row per run.

`video_id` is required without a default: nothing wrote extractions before this version.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("extractions", sa.Column("video_id", sa.Text(), nullable=False))
    op.add_column(
        "extractions", sa.Column("status", sa.Text(), server_default="ok", nullable=False)
    )
    op.add_column("extractions", sa.Column("language", sa.Text(), nullable=True))
    op.add_column(
        "extractions", sa.Column("published_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "extractions",
        sa.Column("sponsor_group", sa.Text(), server_default="unknown", nullable=False),
    )
    op.add_column(
        "extractions",
        sa.Column("details", postgresql.JSONB(), server_default="{}", nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_extractions_status"), "extractions", "status IN ('ok', 'partial', 'failed')"
    )
    op.create_check_constraint(
        op.f("ck_extractions_sponsor_group"),
        "extractions",
        "sponsor_group IN ('sponsored', 'organic', 'unknown')",
    )
    op.create_unique_constraint(
        op.f("uq_runs_product_id_started_at"), "runs", ["product_id", "started_at"]
    )


def downgrade() -> None:
    op.drop_constraint(op.f("uq_runs_product_id_started_at"), "runs", type_="unique")
    op.drop_constraint(op.f("ck_extractions_sponsor_group"), "extractions", type_="check")
    op.drop_constraint(op.f("ck_extractions_status"), "extractions", type_="check")
    for column in ("details", "sponsor_group", "published_at", "language", "status", "video_id"):
        op.drop_column("extractions", column)
