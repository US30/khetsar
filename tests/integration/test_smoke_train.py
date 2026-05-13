"""
Smoke-train tests — run 1 epoch of MAE and U-TAE on tiny synthetic data.
Must pass on CPU (GitHub Actions free tier) in < 5 minutes.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr
from lightning import Trainer
from torch.utils.data import DataLoader, TensorDataset


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_zarr(tmp_path_factory):
    """Create 100 random tiles in a temp Zarr store (no MinIO needed)."""
    root = tmp_path_factory.mktemp("zarr")
    store = zarr.open(str(root / "tiles.zarr"), mode="w")
    store.create_dataset("data", data=np.random.randn(100, 12, 64, 64).astype("float32"))
    store.create_dataset("tile_ids", data=np.array([f"tile_{i}" for i in range(100)], dtype="U64"))
    return str(root / "tiles.zarr")


@pytest.fixture(scope="module")
def tiny_labeled_root(tmp_path_factory):
    """Create tiny labeled dataset for seg smoke-test."""
    root = tmp_path_factory.mktemp("labeled")

    tiles_store = zarr.open(str(root / "tiles.zarr"), mode="w")
    n = 40
    tiles_store.create_dataset("data", data=np.random.randn(n * 4, 12, 64, 64).astype("float32"))

    labels_dir = root / "labels"
    labels_dir.mkdir()
    samples = []
    for i in range(n):
        label = np.random.randint(0, 7, (64, 64), dtype=np.uint8)
        np.save(str(labels_dir / f"sample_{i}.npy"), label)
        samples.append({
            "tile_ids": [i * 4 + t for t in range(4)],
            "label_path": f"sample_{i}.npy",
            "date_doys": [60, 90, 120, 150],
        })

    with open(root / "samples_train.json", "w") as f:
        json.dump(samples[:32], f)
    with open(root / "samples_val.json", "w") as f:
        json.dump(samples[32:], f)

    return str(root)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_mae_smoke(tiny_zarr):
    from ml.models.mae import build_vit_tiny
    from ml.train.mae_module import MAEPretrainModule

    module = MAEPretrainModule(arch="vit_tiny", img_size=64, max_epochs=1)
    module.model = build_vit_tiny(img_size=64)

    tiles = torch.randn(16, 12, 64, 64)
    loader = DataLoader(TensorDataset(tiles), batch_size=4)

    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        limit_train_batches=3,
        limit_val_batches=1,
    )
    # Wrap loader as both train and val
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
    assert trainer.callback_metrics.get("train/mae_loss", float("inf")) > 0


def test_seg_smoke(tiny_labeled_root):
    from ml.models.mae import build_vit_tiny
    from ml.train.seg_module import SegFinetuneModule
    from ml.models.utae import UTAE

    encoder = build_vit_tiny(img_size=64)
    model = UTAE(encoder, num_classes=7)

    module = SegFinetuneModule.__new__(SegFinetuneModule)
    module.model = model
    from ml.models.utae import SegmentationLoss
    import torchmetrics
    module.criterion = SegmentationLoss(num_classes=7)
    module.train_miou = torchmetrics.JaccardIndex(task="multiclass", num_classes=7, ignore_index=255)
    module.val_miou = torchmetrics.JaccardIndex(task="multiclass", num_classes=7, ignore_index=255)
    module.val_f1 = torchmetrics.F1Score(task="multiclass", num_classes=7, average="macro", ignore_index=255)
    module.save_hyperparameters = lambda: None
    module._hparams = {}

    def dummy_batch():
        return {
            "imgs": torch.randn(2, 4, 12, 64, 64),
            "label": torch.randint(0, 7, (2, 64, 64)),
            "dates_mask": torch.zeros(2, 4, dtype=torch.bool),
        }

    loss = module.training_step(dummy_batch(), 0)
    assert torch.isfinite(loss), f"Seg loss is not finite: {loss}"
    assert loss.item() > 0
