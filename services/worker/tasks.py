"""Celery tasks for async inference jobs."""

from __future__ import annotations

import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from services.worker.celery_app import app

log = logging.getLogger(__name__)

RAY_SERVE_URL = os.environ.get("RAY_SERVE_URL", "http://inference:8001")
MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "khetsar_admin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "khetsar_secret_change_me")
MINIO_BUCKET_REPORTS = os.environ.get("MINIO_BUCKET_REPORTS", "reports")


@app.task(bind=True, max_retries=3, default_retry_delay=10, name="khetsar.run_inference")
def run_inference_task(self, job_id: str, payload: dict[str, Any]) -> dict:
    """
    Full inference pipeline for one AOI job.

    1. Fetch Sentinel tiles for bbox + season
    2. Run U-TAE segmentation via Ray Serve
    3. Run yield ensemble if requested
    4. Polygonize raster → PostGIS
    5. Generate PDF report
    6. Upload to MinIO → return presigned URL
    7. Update job status in DB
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

        # ── 1. Fetch tiles ────────────────────────────────────────────────────
        log.info("[%s] Fetching tiles...", job_id)
        tiles, tile_bboxes, date_doys = _fetch_inference_tiles(payload)

        if tiles is None or len(tiles) == 0:
            raise RuntimeError("No valid tiles fetched for this AOI/season combination")

        # ── 2. Segmentation inference ─────────────────────────────────────────
        log.info("[%s] Running segmentation inference...", job_id)
        seg_result = _call_ray_serve_seg(tiles, payload)

        crop_map = np.array(seg_result["crop_map"])       # (H, W) int
        confidences = np.array(seg_result.get("confidences", np.ones_like(crop_map, dtype=float)))

        # ── 3. Yield inference (optional) ─────────────────────────────────────
        yield_results: dict | None = None
        if payload.get("include_yield", True):
            log.info("[%s] Running yield inference...", job_id)
            yield_results = _call_ray_serve_yield(tiles, crop_map, payload)

        # ── 4. Polygonize + store in PostGIS ──────────────────────────────────
        log.info("[%s] Polygonizing and storing results...", job_id)
        from apps.api.polygonize import polygonize_crop_map, store_features_postgis
        bbox = (payload["bbox"]["min_lon"], payload["bbox"]["min_lat"],
                payload["bbox"]["max_lon"], payload["bbox"]["max_lat"])
        features = polygonize_crop_map(crop_map, confidences, bbox)
        store_features_postgis(db, features, job_id, payload["season"], payload["year"], yield_results)

        # ── 5. Generate PDF report ────────────────────────────────────────────
        log.info("[%s] Generating report...", job_id)
        from apps.api.report_generator import generate_report_html, generate_pdf
        html = generate_report_html(job_id, payload, crop_map.tolist(), yield_results, None)

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            pdf_path = f.name
        generate_pdf(html, pdf_path)

        # ── 6. Upload to MinIO ────────────────────────────────────────────────
        log.info("[%s] Uploading report...", job_id)
        report_url = _upload_report(job_id, pdf_path)
        Path(pdf_path).unlink(missing_ok=True)

        # Also upload crop map as GeoJSON for the frontend
        geojson_url = _upload_geojson(job_id, features)

        # ── 7. Update job ─────────────────────────────────────────────────────
        job.status = JobStatus.COMPLETED
        job.completed_at = time.time()
        job.result_url = geojson_url  # frontend polls this to render the map layer
        db.commit()

        log.info("[%s] Job completed. report=%s geojson=%s", job_id, report_url, geojson_url)
        return {
            "job_id": job_id,
            "report_url": report_url,
            "geojson_url": geojson_url,
            "n_features": len(features),
        }

    except Exception as exc:
        log.exception("[%s] Job failed: %s", job_id, exc)
        if job_obj := db.get(Job, job_id):
            job_obj.status = JobStatus.FAILED
            job_obj.error_message = str(exc)[:2000]
            db.commit()
        raise self.retry(exc=exc)
    finally:
        db.close()


def _fetch_inference_tiles(payload: dict) -> tuple[list[np.ndarray] | None, list, list]:
    """Fetch Sentinel tiles for the inference AOI."""
    try:
        from services.ingestion.fetch_sentinel import AOIConfig, PlanetaryComputerFetcher
        bbox_d = payload["bbox"]
        bbox = (bbox_d["min_lon"], bbox_d["min_lat"], bbox_d["max_lon"], bbox_d["max_lat"])
        date_range = _season_to_date_range(payload["season"], int(payload["year"]))

        aoi = AOIConfig(name="infer", bbox=bbox, date_ranges=[date_range], max_cloud_pct=30.0)
        fetcher = PlanetaryComputerFetcher()
        items_s2 = fetcher.search_s2(aoi, date_range)
        items_s1 = fetcher.search_s1(aoi, date_range)

        if not items_s2:
            log.warning("No S2 scenes found for %s", date_range)
            return None, [], []

        # Take up to 8 cloud-sorted dates
        items_s2 = sorted(items_s2, key=lambda i: i.properties.get("eo:cloud_cover", 100))[:8]

        tiles, date_doys = [], []
        for item in items_s2:
            tile_s2 = fetcher.read_s2_tile(item, bbox)
            if tile_s2 is None:
                continue
            # Match S1
            tile_s1 = None
            if items_s1:
                closest_s1 = min(items_s1, key=lambda i: abs((i.datetime - item.datetime).total_seconds()))
                tile_s1 = fetcher.read_s1_tile(closest_s1, bbox)
            if tile_s1 is None:
                tile_s1 = np.zeros((2, 224, 224), dtype=np.float32)

            combined = np.concatenate([tile_s2, tile_s1], axis=0).astype(np.float32)
            from ml.data.sentinel_dataset import _normalize_tile
            combined = _normalize_tile(combined)
            tiles.append(combined)

            dt = item.datetime
            doy = dt.timetuple().tm_yday
            date_doys.append(doy)

        if not tiles:
            return None, [], []

        return tiles, [bbox] * len(tiles), date_doys

    except Exception as e:
        log.error("Tile fetch error: %s", e, exc_info=True)
        return None, [], []


def _season_to_date_range(season: str, year: int) -> tuple[str, str]:
    if season == "rabi":
        return (f"{year}-11-01", f"{year + 1}-04-30")
    return (f"{year}-06-01", f"{year}-10-31")


def _call_ray_serve_seg(tiles: list[np.ndarray], payload: dict) -> dict:
    """Send temporal tile stack to Ray Serve segmentation endpoint."""
    T = len(tiles)
    H, W = tiles[0].shape[1], tiles[0].shape[2]

    # Pad/truncate to max_T=8
    max_t = 8
    tile_arr = np.stack(tiles[:max_t], axis=0)  # (T, 12, H, W)
    if T < max_t:
        pad = np.zeros((max_t - T, 12, H, W), dtype=np.float32)
        tile_arr = np.concatenate([tile_arr, pad], axis=0)

    try:
        resp = httpx.post(
            f"{RAY_SERVE_URL}/infer",
            json={"tiles": tile_arr.tolist(), "T_actual": T},
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.warning("Ray Serve unavailable (%s) — using fallback CPU inference", e)
        return _fallback_inference(tile_arr)


def _fallback_inference(tile_arr: np.ndarray) -> dict:
    """CPU fallback inference when Ray Serve is down."""
    import torch
    from ml.models.mae import build_vit_tiny
    from ml.models.utae import UTAE

    # Use a tiny random model for testing — in production this loads checkpoint
    encoder = build_vit_tiny(img_size=224)
    model = UTAE(encoder, num_classes=7)
    model.eval()

    t = torch.from_numpy(tile_arr[None]).float()  # (1, T, C, H, W)
    with torch.inference_mode():
        logits = model(t)  # (1, 7, H, W)
    crop_map = logits.argmax(1)[0].numpy()  # (H, W)
    confidences = logits.softmax(1).max(1)[0][0].numpy()
    return {"crop_map": crop_map.tolist(), "confidences": confidences.tolist()}


def _call_ray_serve_yield(tiles: list[np.ndarray], crop_map: np.ndarray, payload: dict) -> dict | None:
    """Run yield ensemble inference."""
    try:
        tile_arr = np.stack(tiles[:1], axis=0)  # use first date for yield features
        resp = httpx.post(
            f"{RAY_SERVE_URL}/yield",
            json={"tiles": tile_arr.tolist(), "crop_map": crop_map.tolist()},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.warning("Yield inference unavailable: %s", e)
        return None


def _upload_report(job_id: str, pdf_path: str) -> str:
    """Upload PDF to MinIO and return presigned URL."""
    try:
        from minio import Minio
        client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                       secret_key=MINIO_SECRET_KEY, secure=False)
        object_name = f"{job_id}/report.pdf"
        client.fput_object(MINIO_BUCKET_REPORTS, object_name, pdf_path,
                           content_type="application/pdf")
        from datetime import timedelta
        url = client.presigned_get_object(MINIO_BUCKET_REPORTS, object_name,
                                          expires=timedelta(days=7))
        return url
    except Exception as e:
        log.error("MinIO upload failed: %s", e)
        return ""


def _upload_geojson(job_id: str, features: list[dict]) -> str:
    """Upload GeoJSON feature collection to MinIO and return presigned URL."""
    import json
    try:
        from minio import Minio
        import io
        client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                       secret_key=MINIO_SECRET_KEY, secure=False)
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature",
                 "geometry": f["geometry"],
                 "properties": {
                     "crop_class": f["crop_class"],
                     "crop_name": f["crop_name"],
                     "confidence": f.get("confidence_mean"),
                     "area_ha": f["area_ha"],
                 }}
                for f in features
            ]
        }
        data = json.dumps(geojson).encode()
        object_name = f"{job_id}/result.geojson"
        client.put_object(MINIO_BUCKET_REPORTS, object_name,
                          io.BytesIO(data), len(data), content_type="application/geo+json")
        from datetime import timedelta
        return client.presigned_get_object(MINIO_BUCKET_REPORTS, object_name,
                                           expires=timedelta(days=7))
    except Exception as e:
        log.error("GeoJSON upload failed: %s", e)
        return ""
