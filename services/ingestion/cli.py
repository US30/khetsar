"""CLI entry-point for Sentinel ingestion pipeline."""

from __future__ import annotations

import logging
import os

import click
import yaml

from services.ingestion.fetch_sentinel import AOIConfig, SentinelIngestionPipeline, TileStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@click.group()
def main() -> None:
    pass


@main.command()
@click.option("--config", required=True, help="Path to AOI YAML config")
@click.option("--sensor", default="both", type=click.Choice(["S1", "S2", "both"]))
@click.option("--max-tiles", default=None, type=int)
@click.option("--dry-run", is_flag=True)
def fetch(config: str, sensor: str, max_tiles: int | None, dry_run: bool) -> None:
    """Fetch and store Sentinel tiles for configured AOIs."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    aois = [
        AOIConfig(
            name=aoi["name"],
            bbox=tuple(aoi["bbox"]),
            date_ranges=[tuple(dr) for dr in aoi["date_ranges"]],
            max_cloud_pct=aoi.get("max_cloud_pct", 20.0),
            sensors=["S1", "S2"] if sensor == "both" else [sensor],
        )
        for aoi in cfg["aois"]
    ]

    if dry_run:
        click.echo(f"Dry run — would process {len(aois)} AOIs")
        for aoi in aois:
            click.echo(f"  {aoi.name}: {aoi.bbox} | {len(aoi.date_ranges)} date ranges")
        return

    store = TileStore(
        minio_endpoint=os.environ["MINIO_ENDPOINT"],
        access_key=os.environ["MINIO_ACCESS_KEY"],
        secret_key=os.environ["MINIO_SECRET_KEY"],
        bucket=os.environ["MINIO_BUCKET_TILES"],
    )
    pipeline = SentinelIngestionPipeline(store)
    n = pipeline.run(aois, max_tiles=max_tiles)
    click.echo(f"Ingested {n} tiles")


if __name__ == "__main__":
    main()
