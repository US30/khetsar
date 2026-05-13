"""
Sentinel-1 and Sentinel-2 tile fetcher.

Sources:
  - Sentinel-2 L2A: AWS Open Data (free, no auth) via pystac-client + planetary-computer
  - Sentinel-1 GRD: AWS Open Data via planetary-computer
  - Sentinelhub API: cloud-masked composites for demo/inference AOIs

Writes normalised Zarr tiles to MinIO bucket.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Generator

import numpy as np
import pystac_client
import planetary_computer
import rasterio
import rasterio.mask
import zarr
from minio import Minio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from sentinelhub import (
    BBox,
    CRS,
    DataCollection,
    MimeType,
    SentinelHubRequest,
    SHConfig,
    bbox_to_dimensions,
)
from shapely.geometry import box, mapping

log = logging.getLogger(__name__)

# ── Band order kept consistent throughout the pipeline ─────────────────────────
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
TILE_SIZE = 224   # pixels
RESOLUTION = 10   # metres


@dataclass
class AOIConfig:
    name: str
    bbox: tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    date_ranges: list[tuple[str, str]]       # [(start, end), ...]
    max_cloud_pct: float = 20.0
    sensors: list[str] = field(default_factory=lambda: ["S2", "S1"])


class PlanetaryComputerFetcher:
    """Fetch tiles from Microsoft Planetary Computer STAC (free, no auth required beyond PC signing)."""

    CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
    S2_COLLECTION = "sentinel-2-l2a"
    S1_COLLECTION = "sentinel-1-grd"

    def __init__(self) -> None:
        self.client = pystac_client.Client.open(
            self.CATALOG_URL,
            modifier=planetary_computer.sign_inplace,
        )

    def search_s2(self, aoi: AOIConfig, date_range: tuple[str, str]) -> list[dict]:
        search = self.client.search(
            collections=[self.S2_COLLECTION],
            bbox=aoi.bbox,
            datetime=f"{date_range[0]}/{date_range[1]}",
            query={"eo:cloud_cover": {"lt": aoi.max_cloud_pct}},
        )
        return list(search.items())

    def search_s1(self, aoi: AOIConfig, date_range: tuple[str, str]) -> list[dict]:
        search = self.client.search(
            collections=[self.S1_COLLECTION],
            bbox=aoi.bbox,
            datetime=f"{date_range[0]}/{date_range[1]}",
        )
        return list(search.items())

    def read_s2_tile(self, item: dict, bbox: tuple, tile_size: int = TILE_SIZE) -> np.ndarray | None:
        """Read and reproject S2 bands into a (10, tile_size, tile_size) array."""
        try:
            arrays = []
            for band in S2_BANDS:
                href = item.assets[band].href
                with rasterio.open(href) as src:
                    window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
                    data = src.read(1, window=window, out_shape=(tile_size, tile_size),
                                    resampling=Resampling.bilinear)
                    arrays.append(data.astype(np.float32))
            return np.stack(arrays, axis=0)
        except Exception as e:
            log.warning("S2 read failed: %s", e)
            return None

    def read_s1_tile(self, item: dict, bbox: tuple, tile_size: int = TILE_SIZE) -> np.ndarray | None:
        """Read S1 VV/VH bands into a (2, tile_size, tile_size) array (linear → dB)."""
        try:
            arrays = []
            for band in S1_BANDS:
                href = item.assets[band.lower()].href
                with rasterio.open(href) as src:
                    window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
                    data = src.read(1, window=window, out_shape=(tile_size, tile_size),
                                    resampling=Resampling.bilinear).astype(np.float32)
                    # Convert linear power to dB
                    data = 10 * np.log10(np.maximum(data, 1e-10))
                    arrays.append(data)
            return np.stack(arrays, axis=0)
        except Exception as e:
            log.warning("S1 read failed: %s", e)
            return None


class TileStore:
    """Write tiles to MinIO as a Zarr array."""

    def __init__(
        self,
        minio_endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        zarr_key: str = "tiles.zarr",
        secure: bool = False,
    ) -> None:
        self.client = Minio(minio_endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self.bucket = bucket
        self.zarr_key = zarr_key
        self._ensure_bucket()
        self.store = zarr.open(
            zarr.storage.FSStore(f"s3://{bucket}/{zarr_key}",
                                  key=access_key, secret=secret_key,
                                  client_kwargs={"endpoint_url": f"http://{minio_endpoint}"}),
            mode="a",
        )
        if "data" not in self.store:
            self.store.create_dataset("data", shape=(0, 12, TILE_SIZE, TILE_SIZE),
                                       dtype="float32", chunks=(64, 12, TILE_SIZE, TILE_SIZE))
            self.store.create_dataset("tile_ids", shape=(0,), dtype="U64", chunks=(1000,))

    def _ensure_bucket(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def write_tile(self, tile_s2: np.ndarray, tile_s1: np.ndarray, tile_id: str) -> int:
        """Stack S2 + S1 → 12 channels, normalise, append to Zarr. Returns index."""
        from ml.data.sentinel_dataset import _normalize_tile
        combined = np.concatenate([tile_s2, tile_s1], axis=0)  # (12, H, W)
        normalised = _normalize_tile(combined)

        n = len(self.store["data"])
        self.store["data"].append(normalised[None])
        self.store["tile_ids"].append(np.array([tile_id], dtype="U64"))
        return n


class SentinelIngestionPipeline:
    """Orchestrates fetching + storing tiles for a list of AOIs."""

    def __init__(self, tile_store: TileStore) -> None:
        self.fetcher = PlanetaryComputerFetcher()
        self.store = tile_store

    def _grid_aoi(self, aoi: AOIConfig, tile_degrees: float = 0.02) -> Generator[tuple, None, None]:
        """Yield (min_lon, min_lat, max_lon, max_lat) grid cells covering the AOI."""
        min_lon, min_lat, max_lon, max_lat = aoi.bbox
        lon = min_lon
        while lon < max_lon:
            lat = min_lat
            while lat < max_lat:
                yield (lon, lat, min(lon + tile_degrees, max_lon), min(lat + tile_degrees, max_lat))
                lat += tile_degrees
            lon += tile_degrees

    def run(self, aois: list[AOIConfig], max_tiles: int | None = None) -> int:
        total = 0
        for aoi in aois:
            for date_range in aoi.date_ranges:
                items_s2 = self.fetcher.search_s2(aoi, date_range)
                items_s1 = self.fetcher.search_s1(aoi, date_range)
                log.info("AOI=%s dates=%s  S2=%d S1=%d scenes", aoi.name, date_range, len(items_s2), len(items_s1))

                for item_s2 in items_s2:
                    for grid_bbox in self._grid_aoi(aoi):
                        tile_s2 = self.fetcher.read_s2_tile(item_s2, grid_bbox)
                        if tile_s2 is None:
                            continue
                        # Find nearest S1 scene in time
                        tile_s1 = self._match_s1(item_s2, items_s1, grid_bbox)
                        if tile_s1 is None:
                            continue
                        tile_id = hashlib.md5(f"{aoi.name}_{item_s2.id}_{grid_bbox}".encode()).hexdigest()
                        self.store.write_tile(tile_s2, tile_s1, tile_id)
                        total += 1
                        if max_tiles and total >= max_tiles:
                            log.info("Reached max_tiles=%d", max_tiles)
                            return total
        return total

    @staticmethod
    def _match_s1(item_s2: dict, items_s1: list, bbox: tuple) -> np.ndarray | None:
        """Find temporally closest S1 item and read the tile."""
        if not items_s1:
            return None
        s2_dt = item_s2.datetime
        closest = min(items_s1, key=lambda i: abs((i.datetime - s2_dt).total_seconds()))
        fetcher = PlanetaryComputerFetcher()
        return fetcher.read_s1_tile(closest, bbox)
