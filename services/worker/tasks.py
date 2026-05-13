"""Celery tasks for async inference jobs."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import httpx

from services.worker.celery_app import app

log = logging.getLogger(__name__)

RAY_SERVE_URL = "http://inference:8001"


@app.task(bind=True, max_retries=3, default_retry_delay=10, name="khetsar.run_inference")
def run_inference_task(self, job_id: str, payload: dict[str, Any]) -> dict:
    """
    Orchestrate full inference pipeline for one AOI job.

    Steps:
      1. Fetch Sentinel tiles for the requested bbox + season
      2. Send to Ray Serve for model inference
      3. Post-process results (polygonize, store in PostGIS)
      4. Generate PDF report
      5. Upload outputs to MinIO
      6. Update job status in DB
    """
    from apps.api.db import Job, JobStatus, _SessionLocal

    db = _SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            log.error("Job %s not found", job_id)
            return {"error": "job_not_found"}

        job.status = JobStatus.RUNNING
        db.commit()

        # ── Step 1: Tile fetch ────────────────────────────────────────────────
        tiles_meta = _fetch_tiles(payload)

        # ── Step 2: Inference via Ray Serve ──────────────────────────────────
        seg_result = _call_ray_serve(tiles_meta, payload)

        # ── Step 3: Post-process + store ─────────────────────────────────────
        result_id = str(uuid.uuid4())
        _store_results(db, result_id, job_id, seg_result, payload)

        # ── Step 4 + 5: Report + upload ───────────────────────────────────────
        report_url = _generate_and_upload_report(job_id, result_id, seg_result, payload)

        # ── Step 6: Update job ────────────────────────────────────────────────
        job.status = JobStatus.COMPLETED
        job.completed_at = time.time()
        job.result_url = report_url
        db.commit()
        return {"job_id": job_id, "result_id": result_id, "report_url": report_url}

    except Exception as exc:
        log.exception("Job %s failed", job_id)
        if job := db.get(Job, job_id):
            job.status = JobStatus.FAILED
            job.error_message = str(exc)
            db.commit()
        raise self.retry(exc=exc)
    finally:
        db.close()


def _fetch_tiles(payload: dict) -> dict:
    """Fetch tiles from Planetary Computer for the requested bbox + dates."""
    from services.ingestion.fetch_sentinel import AOIConfig, PlanetaryComputerFetcher
    bbox = payload["bbox"]
    season = payload["season"]
    year = int(payload["year"])
    date_range = _season_to_date_range(season, year)

    aoi = AOIConfig(
        name="inference_aoi",
        bbox=(bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]),
        date_ranges=[date_range],
        max_cloud_pct=30.0,
    )
    fetcher = PlanetaryComputerFetcher()
    items_s2 = fetcher.search_s2(aoi, date_range)
    return {"aoi": aoi, "items_s2": items_s2, "date_range": date_range}


def _season_to_date_range(season: str, year: int) -> tuple[str, str]:
    if season == "rabi":
        return (f"{year}-11-01", f"{year + 1}-04-30")
    return (f"{year}-06-01", f"{year}-10-31")


def _call_ray_serve(tiles_meta: dict, payload: dict) -> dict:
    """Send tiles to Ray Serve inference endpoint."""
    try:
        resp = httpx.post(
            f"{RAY_SERVE_URL}/infer",
            json={"tiles_meta": tiles_meta, "payload": payload},
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.error("Ray Serve call failed: %s", e)
        return {"crop_map": None, "yield_map": None, "change_map": None}


def _store_results(db: object, result_id: str, job_id: str, seg_result: dict, payload: dict) -> None:
    """Polygonize raster outputs + store in PostGIS."""
    pass  # implemented in Week 10


def _generate_and_upload_report(job_id: str, result_id: str, seg_result: dict, payload: dict) -> str:
    """Generate PDF report + upload to MinIO, return presigned URL."""
    return f"s3://reports/{job_id}/report.pdf"  # placeholder
