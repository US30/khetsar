"""
DVC Stage: tile_and_filter

Reads raw Sentinel-1/2 scenes from data/raw/, tiles them into 224×224 chips,
applies cloud masking + nodata filtering, normalises, and writes a Zarr array
to data/processed/tiles/tiles.zarr.

Also writes per-sensor Zarr arrays for single-sensor ablation experiments.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml
import zarr
from tqdm import tqdm

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_cloud_mask(s2_tile: np.ndarray, scl_tile: np.ndarray, cfg: dict) -> np.ndarray:
    """Return boolean mask: True = invalid (cloud/shadow/nodata)."""
    mask = np.zeros(scl_tile.shape, dtype=bool)
    for v in cfg["cloud_mask"]["mask_values"]:
        mask |= scl_tile == v

    # Dilate mask to catch cloud edges
    from scipy.ndimage import binary_dilation
    struct = np.ones((cfg["cloud_mask"]["dilate_pixels"],) * 2, dtype=bool)
    mask = binary_dilation(mask, structure=struct)
    return mask


def normalise_tile(tile: np.ndarray, cfg: dict) -> np.ndarray:
    means = np.array(cfg["band_stats"]["means"], dtype=np.float32)
    stds = np.array(cfg["band_stats"]["stds"], dtype=np.float32)
    return ((tile.astype(np.float32) - means[:, None, None]) / stds[:, None, None]).clip(-5, 5)


def linear_to_db(arr: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(arr, 1e-10))


def process_raw_zarr(raw_s2_zarr: str, raw_s1_zarr: str, out_dir: Path, cfg: dict) -> dict:
    """Tile, filter, normalise and write output Zarr."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_size = cfg["tile_size"]
    min_valid = cfg["min_valid_fraction"]

    # Open inputs
    s2_store = zarr.open(raw_s2_zarr, mode="r")
    s1_store = zarr.open(raw_s1_zarr, mode="r")
    s2_data = s2_store["data"]  # (N, 10, H, W)
    s1_data = s1_store["data"]  # (N, 2, H, W)
    scl_data = s2_store.get("scl", None)  # optional SCL band

    n_scenes = len(s2_data)

    # Output stores
    out_combined = zarr.open(str(out_dir / "tiles.zarr"), mode="w")
    combined_ds = out_combined.create_dataset(
        "data", shape=(0, 12, tile_size, tile_size),
        dtype="float32", chunks=(64, 12, tile_size, tile_size)
    )
    out_combined.create_dataset("tile_ids", shape=(0,), dtype="U128", chunks=(1000,))
    out_combined.create_dataset("scene_ids", shape=(0,), dtype="int32", chunks=(1000,))

    # Single-sensor stores for ablations
    out_s2 = zarr.open(str(out_dir / "tiles_s2only.zarr"), mode="w")
    s2_ds = out_s2.create_dataset("data", shape=(0, 10, tile_size, tile_size),
                                    dtype="float32", chunks=(64, 10, tile_size, tile_size))
    out_s1 = zarr.open(str(out_dir / "tiles_s1only.zarr"), mode="w")
    s1_ds = out_s1.create_dataset("data", shape=(0, 2, tile_size, tile_size),
                                    dtype="float32", chunks=(64, 2, tile_size, tile_size))

    total_written = 0
    total_dropped = 0
    stats = {"scenes": n_scenes, "tiles_written": 0, "tiles_dropped": 0}

    for scene_idx in tqdm(range(n_scenes), desc="Tiling scenes"):
        s2_scene = s2_data[scene_idx]  # (10, H, W)
        s1_scene = s1_data[scene_idx]  # (2, H, W)
        _, H, W = s2_scene.shape

        # Convert S1 to dB if needed
        if cfg.get("sensors", {}).get("s1_to_db", True):
            s1_scene = linear_to_db(s1_scene)

        scl_scene = scl_data[scene_idx] if scl_data is not None else None

        for row in range(0, H - tile_size + 1, tile_size - cfg.get("overlap", 0)):
            for col in range(0, W - tile_size + 1, tile_size - cfg.get("overlap", 0)):
                s2_tile = s2_scene[:, row:row + tile_size, col:col + tile_size]
                s1_tile = s1_scene[:, row:row + tile_size, col:col + tile_size]

                # Drop tiles with too many nodata pixels
                valid_frac = (s2_tile[0] > 0).mean()
                if valid_frac < min_valid:
                    total_dropped += 1
                    continue

                # Cloud masking
                if scl_scene is not None and cfg["cloud_mask"]["use_scl"]:
                    scl_tile = scl_scene[row:row + tile_size, col:col + tile_size]
                    cloud_mask = apply_cloud_mask(s2_tile, scl_tile, cfg)
                    cloud_frac = cloud_mask.mean()
                    if cloud_frac > (1 - min_valid):
                        total_dropped += 1
                        continue

                # Normalise
                combined = np.concatenate([s2_tile, s1_tile], axis=0)  # (12, H, W)
                combined_norm = normalise_tile(combined, cfg)
                s2_norm = combined_norm[:10]
                s1_norm = combined_norm[10:]

                tile_id = f"s{scene_idx:06d}_r{row:04d}_c{col:04d}"
                combined_ds.append(combined_norm[None])
                out_combined["tile_ids"].append(np.array([tile_id], dtype="U128"))
                out_combined["scene_ids"].append(np.array([scene_idx], dtype="int32"))
                s2_ds.append(s2_norm[None])
                s1_ds.append(s1_norm[None])
                total_written += 1

    stats["tiles_written"] = total_written
    stats["tiles_dropped"] = total_dropped
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/tiling.yaml")
    parser.add_argument("--raw-s2", default="data/raw/sentinel2/raw.zarr")
    parser.add_argument("--raw-s1", default="data/raw/sentinel1/raw.zarr")
    parser.add_argument("--out-dir", default="data/processed/tiles")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)

    log.info("Starting tile_and_filter: tile_size=%d resolution=%dm", cfg["tile_size"], cfg["resolution"])
    stats = process_raw_zarr(args.raw_s2, args.raw_s1, out_dir, cfg)
    log.info("Done. Written=%d Dropped=%d", stats["tiles_written"], stats["tiles_dropped"])

    stats_path = Path("reports/metrics/tiling_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
