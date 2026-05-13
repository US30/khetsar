"""CLI for Ray Serve inference service."""

from __future__ import annotations

import click


@click.group()
def main() -> None:
    pass


@main.command()
def serve() -> None:
    """Start Ray Serve deployment."""
    from services.inference.ray_deployment import start_serve
    start_serve()


if __name__ == "__main__":
    main()
