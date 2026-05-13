"""Training CLI — wraps Lightning CLI with Hydra config support."""

from __future__ import annotations

import sys

from lightning.pytorch.cli import LightningCLI


def main() -> None:
    LightningCLI(save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    main()
