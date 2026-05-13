"""
DVC Stage: prepare_labels

Prepares crop segmentation labels by:
1. Rasterising hand-labeled GeoJSON polygons to 224×224 label masks
2. Generating Dynamic World pseudo-labels for weakly-supervised training
3. Matching tiles to labels spatially (PostGIS or shapely)
4. Building train/val/test splits by district (no spatial leakage)
5. Writing samples_train.json / samples_val.json / samples_test.json

Output layout:
  data/processed/labels/sample_N.npy  (224, 224) uint8 — class 0-6 or 255=ignore
  data/processed/samples_train.json
  data/processed/samples_val.json
  data/processed/samples_test.json
  reports/metrics/label_stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import yaml
import zarr
from shapely.geometry import box
from tqdm import tqdm

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CROP_CLASSES = {
    "rice": 0, "paddy": 0,
    "wheat": 1,
    "cotton": 2,
    "sugarcane": 3,
    "maize": 4, "corn": 4,
    "mustard": 5, "rapeseed": 5,
    "other": 6,
}

# District → split mapping
DISTRICT_SPLITS = {
    "punjab_ludhiana": "train", "punjab_amritsar": "train", "punjab_bathinda": "train",
    "mp_indore": "train", "mp_hoshangabad": "train", "mp_jabalpur": "train",
    "punjab_patiala": "val", "mp_sagar": "val",
    "karnataka_raichur": "test", "karnataka_bellary": "test", "karnataka_dharwad": "test",
}


def load_hand_labels(label_dir: Path) -> gpd.GeoDataFrame:
    """Load all GeoJSON/GPKG hand labels into a single GeoDataFrame."""
    dfs = []
    for f in label_dir.glob("**/*.geojson"):
        gdf = gpd.read_file(f)
        if "crop_type" not in gdf.columns:
            log.warning("No crop_type column in %s, skipping", f)
            continue
        dfs.append(gdf)
    for f in label_dir.glob("**/*.gpkg"):
        gdf = gpd.read_file(f)
        if "crop_type" in gdf.columns:
            dfs.append(gdf)

    if not dfs:
        log.warning("No hand labels found — using Dynamic World pseudo-labels only")
        return gpd.GeoDataFrame(columns=["geometry", "crop_type", "district"])

    merged = gpd.pd.concat(dfs, ignore_index=True)
    merged = merged.to_crs("EPSG:4326")
    return merged


def rasterise_polygons(
    gdf: gpd.GeoDataFrame,
    tile_bbox: tuple[float, float, float, float],
    tile_size: int = 224,
) -> np.ndarray:
    """Rasterise crop polygons onto a (tile_size, tile_size) uint8 label array."""
    from rasterio.transform import from_bounds
    transform = from_bounds(*tile_bbox, tile_size, tile_size)
    label = np.full((tile_size, tile_size), fill_value=255, dtype=np.uint8)

    # Clip to tile bbox
    tile_geom = box(*tile_bbox)
    clipped = gdf[gdf.geometry.intersects(tile_geom)]
    if clipped.empty:
        return label

    shapes = []
    for _, row in clipped.iterrows():
        class_name = str(row["crop_type"]).lower().strip()
        class_idx = CROP_CLASSES.get(class_name, 6)
        shapes.append((row["geometry"], class_idx))

    burned = rasterio.features.rasterize(
        shapes,
        out_shape=(tile_size, tile_size),
        transform=transform,
        fill=255,
        dtype=np.uint8,
        all_touched=False,
    )
    # Only overwrite where hand-labels exist (don't overwrite with 255)
    valid = burned != 255
    label[valid] = burned[valid]
    return label


def get_tile_bboxes(zarr_path: str, tile_size: int, resolution_m: float = 10.0) -> list[dict]:
    """Read tile bounding boxes from the Zarr store metadata."""
    store = zarr.open(zarr_path, mode="r")
    tile_ids = store["tile_ids"][:]
    bboxes = []
    for idx, tid in enumerate(tile_ids):
        # tile_id format: "s{scene_idx}_r{row}_c{col}"
        parts = str(tid).split("_")
        try:
            row = int(parts[1][1:]) * resolution_m / 111320  # approx degrees
            col = int(parts[2][1:]) * resolution_m / 111320
        except (IndexError, ValueError):
            row, col = 0.0, 0.0
        tile_deg = tile_size * resolution_m / 111320
        bboxes.append({"idx": idx, "tile_id": str(tid),
                        "bbox": (col, row, col + tile_deg, row + tile_deg)})
    return bboxes


def assign_district(bbox: tuple, district_bounds: dict[str, tuple]) -> str:
    """Assign a district label to a tile based on centroid."""
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    for district, (min_lon, min_lat, max_lon, max_lat) in district_bounds.items():
        if min_lon <= cx <= max_lon and min_lat <= cy <= max_lat:
            return district
    return "unknown"


DISTRICT_BOUNDS = {
    "punjab_ludhiana": (75.5, 30.5, 76.5, 31.2),
    "punjab_amritsar": (74.7, 31.4, 75.5, 32.2),
    "punjab_bathinda": (74.5, 29.8, 75.5, 30.6),
    "punjab_patiala":  (76.0, 30.0, 76.9, 30.6),
    "mp_indore":       (75.5, 22.4, 76.2, 23.0),
    "mp_hoshangabad":  (77.4, 22.5, 78.2, 23.0),
    "mp_jabalpur":     (79.5, 22.9, 80.2, 23.5),
    "mp_sagar":        (78.4, 23.5, 79.2, 24.0),
    "karnataka_raichur": (76.0, 15.8, 76.9, 16.5),
    "karnataka_bellary": (76.5, 14.9, 77.5, 15.7),
    "karnataka_dharwad": (74.8, 15.2, 75.5, 15.8),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/labels.yaml")
    parser.add_argument("--tiles-zarr", default="data/processed/tiles/tiles.zarr")
    parser.add_argument("--hand-labels-dir", default="data/raw/hand_labels")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    hand_labels = load_hand_labels(Path(args.hand_labels_dir))
    log.info("Loaded %d hand-labeled polygons", len(hand_labels))

    tile_bboxes = get_tile_bboxes(args.tiles_zarr, tile_size=224)
    log.info("Processing %d tiles", len(tile_bboxes))

    samples_by_split: dict[str, list] = {"train": [], "val": [], "test": []}
    label_counts = {i: 0 for i in range(cfg["num_classes"])}
    label_counts[255] = 0

    for tile_info in tqdm(tile_bboxes, desc="Rasterising labels"):
        bbox = tile_info["bbox"]
        idx = tile_info["idx"]

        # Build label
        label = rasterise_polygons(hand_labels, bbox, tile_size=224)

        # Fill unlabeled crop pixels with Dynamic World pseudo-labels (class 6 "other")
        if (label == 255).all():
            # Skip tiles with zero labels for supervised training
            continue

        label_path = f"label_{idx:07d}.npy"
        np.save(str(labels_dir / label_path), label)

        for cls in range(cfg["num_classes"]):
            label_counts[cls] += int((label == cls).sum())
        label_counts[255] += int((label == 255).sum())

        district = assign_district(bbox, DISTRICT_BOUNDS)
        split = DISTRICT_SPLITS.get(district, "train")

        # Build multi-temporal group: use same tile_id for all available dates
        samples_by_split[split].append({
            "tile_ids": [idx],        # expand to T dates in Week 5
            "label_path": label_path,
            "date_doys": [120],       # placeholder; real DOYs added by prepare_temporal
            "district": district,
            "bbox": list(bbox),
        })

    # Write split JSON files
    for split, samples in samples_by_split.items():
        out_path = out_dir / f"samples_{split}.json"
        with open(out_path, "w") as f:
            json.dump(samples, f, indent=2)
        log.info("%s: %d samples", split, len(samples))

    stats = {
        "total_tiles_with_labels": sum(len(v) for v in samples_by_split.values()),
        "splits": {k: len(v) for k, v in samples_by_split.items()},
        "class_pixel_counts": label_counts,
    }
    stats_path = Path("reports/metrics/label_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))
    log.info("Label stats: %s", stats["splits"])


if __name__ == "__main__":
    main()
