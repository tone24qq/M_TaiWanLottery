"""Track physical-board identity and forecast/outcome chronology."""

from alembic import op
import sqlalchemy as sa

revision = "c103_layout_oos"
down_revision = "c102_digit_dataset"
branch_labels = depends_on = None


def upgrade():
    op.add_column("layout_runs", sa.Column("physical_board_id", sa.String(200)))
    op.add_column("layout_runs", sa.Column("frozen_at", sa.DateTime(timezone=True)))
    op.add_column("layout_runs", sa.Column("resolved_at", sa.DateTime(timezone=True)))
    op.create_index("ix_layout_runs_oos_board", "layout_runs", ["rows", "cols", "physical_board_id", "id"])


def downgrade():
    op.drop_index("ix_layout_runs_oos_board", table_name="layout_runs")
    op.drop_column("layout_runs", "resolved_at")
    op.drop_column("layout_runs", "frozen_at")
    op.drop_column("layout_runs", "physical_board_id")
