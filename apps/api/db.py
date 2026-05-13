"""SQLAlchemy + PostGIS models and session factory."""

from __future__ import annotations

import enum
import os
from typing import Generator

from geoalchemy2 import Geometry
from sqlalchemy import JSON, Column, Enum, Float, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Job(Base):
    __tablename__ = "inference_jobs"

    id = Column(String(36), primary_key=True)
    status = Column(Enum(JobStatus), nullable=False, default=JobStatus.PENDING)
    request_payload = Column(JSON, nullable=False)
    created_at = Column(Float, nullable=False)
    completed_at = Column(Float, nullable=True)
    result_url = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)


class InferenceResult(Base):
    __tablename__ = "inference_results"

    id = Column(String(36), primary_key=True)
    job_id = Column(String(36), nullable=False)
    geom = Column(Geometry("MULTIPOLYGON", srid=4326))
    crop_class = Column(String(32))
    confidence = Column(Float)
    yield_mean_kg_ha = Column(Float, nullable=True)
    yield_std_kg_ha = Column(Float, nullable=True)
    season = Column(String(16))
    year = Column(String(4))


_engine = create_engine(
    os.environ.get("DATABASE_URL", "postgresql://khetsar:khetsar_pg@localhost:5432/khetsar"),
    pool_pre_ping=True,
    pool_size=5,
)
_SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    Base.metadata.create_all(_engine)
