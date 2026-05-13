"""
Evidently-based data + model drift monitoring.

Runs on a schedule (Celery beat or standalone cron) against
recent inference inputs vs. training reference distribution.

Alerts fire to Prometheus gauge (scraped by Grafana) and optionally
to a Slack/Discord webhook via DRIFT_WEBHOOK_URL env var.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from evidently.metrics import (
    DataDriftTable,
    DatasetDriftMetric,
    ColumnDriftMetric,
)
from evidently.report import Report
from evidently import ColumnMapping
from prometheus_client import Gauge, push_to_gateway

log = logging.getLogger(__name__)

DRIFT_PSI_THRESHOLD = float(os.environ.get("DRIFT_PSI_THRESHOLD", "0.2"))
DRIFT_WEBHOOK_URL = os.environ.get("DRIFT_WEBHOOK_URL", "")
PUSHGATEWAY_URL = os.environ.get("PUSHGATEWAY_URL", "http://localhost:9091")

# Prometheus metrics
DRIFT_SCORE = Gauge("khetsar_drift_score", "Dataset drift score (share of drifted features)",
                    ["model", "split"])
FEATURE_DRIFT = Gauge("khetsar_feature_drift_psi", "Per-feature PSI drift score",
                      ["model", "feature"])


BAND_NAMES = [
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
    "S1_VV", "S1_VH",
]


def load_reference_stats(ref_path: str = "reports/drift_reference.json") -> dict | None:
    p = Path(ref_path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_reference_stats(tiles_zarr: str, out_path: str = "reports/drift_reference.json") -> None:
    """Compute and save band statistics from training tiles as drift reference."""
    import zarr
    store = zarr.open(tiles_zarr, mode="r")
    data = store["data"]  # (N, 12, H, W)
    n = min(len(data), 5000)
    indices = np.random.choice(len(data), n, replace=False)

    stats = {}
    for band_idx, name in enumerate(BAND_NAMES):
        values = []
        for idx in indices:
            tile = data[idx][band_idx]
            values.append(float(tile.mean()))
        arr = np.array(values)
        stats[name] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "p5": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
            "samples": values[:500],  # keep subset for Evidently
        }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(stats, indent=2))
    log.info("Saved drift reference → %s", out_path)


def run_drift_check(
    current_tiles: np.ndarray,
    ref_path: str = "reports/drift_reference.json",
    report_dir: str = "reports/drift/",
) -> dict:
    """
    Check if current inference tiles have drifted from training distribution.

    current_tiles: (N, 12, H, W) float32 normalised tiles
    Returns: dict with drift_detected, drift_score, per_band_psi
    """
    import pandas as pd

    ref_stats = load_reference_stats(ref_path)
    if ref_stats is None:
        log.warning("No drift reference found — skipping drift check")
        return {"drift_detected": False, "drift_score": 0.0, "note": "no reference"}

    # Compute per-band mean across spatial dims for each tile
    n = len(current_tiles)
    current_means = {}
    for band_idx, name in enumerate(BAND_NAMES):
        current_means[name] = [float(current_tiles[i][band_idx].mean()) for i in range(n)]

    # Build DataFrames for Evidently
    ref_df = pd.DataFrame({name: ref_stats[name]["samples"][:n] for name in BAND_NAMES})
    cur_df = pd.DataFrame(current_means)

    report = Report(metrics=[DatasetDriftMetric(), DataDriftTable()])
    report.run(reference_data=ref_df, current_data=cur_df)
    result = report.as_dict()

    drift_score = result["metrics"][0]["result"]["drift_share"]
    drifted_features = result["metrics"][0]["result"]["number_of_drifted_columns"]
    drift_detected = drift_score > DRIFT_PSI_THRESHOLD

    # Per-band PSI approximation (|mean_diff| / std_ref)
    per_band_psi = {}
    for name in BAND_NAMES:
        ref_mean = ref_stats[name]["mean"]
        ref_std = max(ref_stats[name]["std"], 1e-6)
        cur_mean = np.mean(current_means[name])
        psi = abs(cur_mean - ref_mean) / ref_std
        per_band_psi[name] = float(psi)
        FEATURE_DRIFT.labels(model="seg", feature=name).set(psi)

    DRIFT_SCORE.labels(model="seg", split="inference").set(drift_score)

    # Push to Prometheus Pushgateway
    try:
        push_to_gateway(PUSHGATEWAY_URL, job="khetsar_drift", registry=None)
    except Exception as e:
        log.debug("Pushgateway unavailable: %s", e)

    # Save HTML report
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report.save_html(f"{report_dir}/drift_{ts}.html")

    if drift_detected:
        _send_alert(drift_score, drifted_features, per_band_psi)

    return {
        "drift_detected": drift_detected,
        "drift_score": float(drift_score),
        "drifted_features": int(drifted_features),
        "per_band_psi": per_band_psi,
        "timestamp": ts,
    }


def _send_alert(drift_score: float, n_drifted: int, per_band_psi: dict) -> None:
    if not DRIFT_WEBHOOK_URL:
        log.warning("DRIFT DETECTED (score=%.3f, n_features=%d) — no webhook configured",
                    drift_score, n_drifted)
        return

    top_bands = sorted(per_band_psi.items(), key=lambda x: -x[1])[:3]
    msg = {
        "text": (
            f":rotating_light: *KhetSAR Drift Alert*\n"
            f"Drift score: `{drift_score:.3f}` (threshold: `{DRIFT_PSI_THRESHOLD}`)\n"
            f"Drifted features: `{n_drifted}`\n"
            f"Top drifted bands: {', '.join(f'{b}={v:.2f}' for b, v in top_bands)}\n"
            f"Action: consider retraining or checking data quality."
        )
    }
    try:
        requests.post(DRIFT_WEBHOOK_URL, json=msg, timeout=10)
    except Exception as e:
        log.error("Webhook send failed: %s", e)
