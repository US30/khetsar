"""
Raster-to-vector conversion: crop maps → PostGIS multipolygons.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import rasterio.features
from rasterio.transform import from_bounds
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

log = logging.getLogger(__name__)

CROP_NAMES = ["rice", "wheat", "cotton", "sugarcane", "maize", "mustard", "other"]


def polygonize_crop_map(
    crop_map: np.ndarray,
    confidences: np.ndarray,
    bbox: tuple[float, float, float, float],
    min_area_ha: float = 0.1,
) -> list[dict]:
    """
    Convert (H, W) crop class raster to a list of feature dicts with geometry + attributes.

    Returns list of:
      {crop_class, crop_name, geometry (WKT), confidence_mean, area_ha}
    """
    h, w = crop_map.shape
    transform = from_bounds(*bbox, w, h)
    pixel_area_ha = ((bbox[2] - bbox[0]) * 111320 / w) * ((bbox[3] - bbox[1]) * 111320 / h) / 10000

    features = []
    for cls in range(len(CROP_NAMES)):
        class_mask = (crop_map == cls).astype(np.uint8)
        if class_mask.sum() == 0:
            continue

        shapes = list(rasterio.features.shapes(class_mask, transform=transform))
        polys = [shape(geom) for geom, val in shapes if val == 1]
        if not polys:
            continue

        merged = unary_union(polys)
        area_ha = float(class_mask.sum() * pixel_area_ha)
        if area_ha < min_area_ha:
            continue

        conf_mean = float(confidences[crop_map == cls].mean()) if confidences is not None else None

        features.append({
            "id": str(uuid.uuid4()),
            "crop_class": cls,
            "crop_name": CROP_NAMES[cls],
            "geometry": merged.__geo_interface__,
            "confidence_mean": conf_mean,
            "area_ha": area_ha,
        })

    return features


def store_features_postgis(
    db_session: object,
    features: list[dict],
    job_id: str,
    season: str,
    year: int,
    yield_results: dict | None,
) -> None:
    """Write polygonized features into InferenceResult table."""
    from apps.api.db import InferenceResult
    from geoalchemy2.shape import from_shape
    from shapely.geometry import shape as shapely_shape

    for feat in features:
        geom = shapely_shape(feat["geometry"])
        yield_data = (yield_results or {}).get(feat["crop_name"], {})
        result = InferenceResult(
            id=feat["id"],
            job_id=job_id,
            geom=from_shape(geom, srid=4326),
            crop_class=feat["crop_name"],
            confidence=feat.get("confidence_mean"),
            yield_mean_kg_ha=yield_data.get("mean_kg_ha"),
            yield_std_kg_ha=yield_data.get("std_kg_ha"),
            season=season,
            year=str(year),
        )
        db_session.add(result)

    db_session.commit()
    log.info("Stored %d crop polygons for job %s", len(features), job_id)
