"""Initial schema — inference_jobs + inference_results with PostGIS geometry

Revision ID: 0001
Revises:
Create Date: 2026-05-13
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from geoalchemy2 import Geometry

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis_topology")
    op.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')

    op.create_table(
        "inference_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("status", sa.Enum("pending", "running", "completed", "failed",
                                     name="jobstatus"), nullable=False, server_default="pending"),
        sa.Column("request_payload", sa.JSON, nullable=False),
        sa.Column("created_at", sa.Float, nullable=False),
        sa.Column("completed_at", sa.Float, nullable=True),
        sa.Column("result_url", sa.Text, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
    )

    op.create_table(
        "inference_results",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("inference_jobs.id"), nullable=False),
        sa.Column("geom", Geometry("MULTIPOLYGON", srid=4326), nullable=True),
        sa.Column("crop_class", sa.String(32), nullable=True),
        sa.Column("confidence", sa.Float, nullable=True),
        sa.Column("yield_mean_kg_ha", sa.Float, nullable=True),
        sa.Column("yield_std_kg_ha", sa.Float, nullable=True),
        sa.Column("season", sa.String(16), nullable=True),
        sa.Column("year", sa.String(4), nullable=True),
    )

    op.create_index("ix_inference_jobs_status", "inference_jobs", ["status"])
    op.create_index("ix_inference_results_job_id", "inference_results", ["job_id"])


def downgrade() -> None:
    op.drop_table("inference_results")
    op.drop_table("inference_jobs")
    op.execute("DROP TYPE IF EXISTS jobstatus")
