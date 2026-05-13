"""
KhetSAR FastAPI gateway.

Endpoints:
  POST /api/v1/jobs/infer    — Submit AOI inference job (async via Celery)
  GET  /api/v1/jobs/{job_id} — Poll job status + result URL
  GET  /api/v1/health        — Health check
  GET  /metrics              — Prometheus metrics
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Annotated

import sentry_sdk
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, field_validator
from starlette.responses import Response

from apps.api.db import get_db, Job, JobStatus
from services.worker.tasks import run_inference_task

log = logging.getLogger(__name__)

sentry_sdk.init(dsn=os.getenv("SENTRY_DSN", ""), traces_sample_rate=0.1)

app = FastAPI(
    title="KhetSAR API",
    description="Earth observation crop segmentation & yield forecasting",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter("khetsar_api_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("khetsar_api_latency_seconds", "Request latency", ["endpoint"])
JOBS_SUBMITTED = Counter("khetsar_jobs_submitted_total", "Total jobs submitted")
JOBS_COMPLETED = Counter("khetsar_jobs_completed_total", "Total jobs completed", ["status"])


# ── Request / Response schemas ────────────────────────────────────────────────

class BBoxModel(BaseModel):
    min_lon: float = Field(..., ge=-180, le=180)
    min_lat: float = Field(..., ge=-90, le=90)
    max_lon: float = Field(..., ge=-180, le=180)
    max_lat: float = Field(..., ge=-90, le=90)

    @field_validator("max_lon")
    @classmethod
    def lon_order(cls, v: float, info: object) -> float:
        if hasattr(info, "data") and "min_lon" in info.data and v <= info.data["min_lon"]:
            raise ValueError("max_lon must be > min_lon")
        return v

    @field_validator("max_lat")
    @classmethod
    def lat_order(cls, v: float, info: object) -> float:
        if hasattr(info, "data") and "min_lat" in info.data and v <= info.data["min_lat"]:
            raise ValueError("max_lat must be > min_lat")
        return v

    @property
    def area_deg2(self) -> float:
        return (self.max_lon - self.min_lon) * (self.max_lat - self.min_lat)


class InferRequest(BaseModel):
    bbox: BBoxModel
    season: str = Field(..., pattern="^(rabi|kharif)$")
    year: int = Field(..., ge=2019, le=2025)
    include_yield: bool = True
    include_change: bool = True
    model_version: str = "latest"

    @field_validator("bbox")
    @classmethod
    def bbox_size(cls, v: BBoxModel) -> BBoxModel:
        if v.area_deg2 > 1.0:
            raise ValueError("AOI too large — maximum 1 degree² (~100 km²)")
        return v


class JobResponse(BaseModel):
    job_id: str
    status: str
    created_at: float
    result_url: str | None = None
    error: str | None = None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/v1/health")
async def health() -> dict:
    return {"status": "ok", "service": "khetsar-api", "timestamp": time.time()}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/jobs/infer", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_inference(req: InferRequest, db=Depends(get_db)) -> JobResponse:
    job_id = str(uuid.uuid4())
    job = Job(
        id=job_id,
        status=JobStatus.PENDING,
        request_payload=req.model_dump(),
        created_at=time.time(),
    )
    db.add(job)
    db.commit()

    # Dispatch to Celery
    run_inference_task.apply_async(
        kwargs={"job_id": job_id, "payload": req.model_dump()},
        task_id=job_id,
    )

    JOBS_SUBMITTED.inc()
    log.info("Submitted job %s for bbox=%s season=%s/%d", job_id, req.bbox, req.season, req.year)
    return JobResponse(job_id=job_id, status=JobStatus.PENDING, created_at=job.created_at)


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str, db=Depends(get_db)) -> JobResponse:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse(
        job_id=job.id,
        status=job.status,
        created_at=job.created_at,
        result_url=job.result_url,
        error=job.error_message,
    )
