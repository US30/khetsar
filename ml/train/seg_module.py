"""PyTorch Lightning module for U-TAE crop segmentation fine-tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchmetrics
from lightning import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from ml.models.mae import SentinelMAE, build_vit_small
from ml.models.utae import UTAE, SegmentationLoss

CROP_CLASSES = ["rice", "wheat", "cotton", "sugarcane", "maize", "mustard", "other"]
NUM_CLASSES = len(CROP_CLASSES)


class SegFinetuneModule(LightningModule):

    def __init__(
        self,
        mae_checkpoint: str | None = None,
        arch: str = "vit_small",
        num_classes: int = NUM_CLASSES,
        base_lr: float = 3e-4,
        weight_decay: float = 1e-4,
        unfreeze_encoder_epoch: int = 5,
        max_epochs: int = 60,
        steps_per_epoch: int = 500,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        encoder = build_vit_small() if arch == "vit_small" else build_vit_small()
        if mae_checkpoint:
            state = torch.load(mae_checkpoint, map_location="cpu", weights_only=True)
            encoder.load_state_dict(state, strict=False)

        self.model = UTAE(encoder, num_classes=num_classes)
        self.criterion = SegmentationLoss(num_classes=num_classes)

        self.train_miou = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=255)
        self.val_miou = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=255)
        self.val_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average="macro", ignore_index=255)

    def forward(self, imgs: torch.Tensor, dates_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.model(imgs, dates_mask)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self.model(batch["imgs"], batch.get("dates_mask"))
        loss = self.criterion(logits, batch["label"])
        preds = logits.argmax(dim=1)
        self.train_miou(preds, batch["label"])
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/mIoU", self.train_miou, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self.model(batch["imgs"], batch.get("dates_mask"))
        loss = self.criterion(logits, batch["label"])
        preds = logits.argmax(dim=1)
        self.val_miou(preds, batch["label"])
        self.val_f1(preds, batch["label"])
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/mIoU", self.val_miou, prog_bar=True, sync_dist=True)
        self.log("val/F1", self.val_f1, sync_dist=True)

    def on_train_epoch_start(self) -> None:
        if self.current_epoch == self.hparams.unfreeze_encoder_epoch:
            self.model.unfreeze_encoder(last_n_blocks=4)
            self.log("info/encoder_unfrozen", 1.0)

    def configure_optimizers(self) -> dict:
        hp = self.hparams
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=hp.base_lr,
            weight_decay=hp.weight_decay,
        )
        scheduler = OneCycleLR(
            optimizer,
            max_lr=hp.base_lr,
            steps_per_epoch=hp.steps_per_epoch,
            epochs=hp.max_epochs,
            pct_start=0.05,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
