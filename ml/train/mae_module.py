"""PyTorch Lightning module for MAE pretraining on Sentinel tiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from lightning import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ml.models.mae import SentinelMAE, build_vit_small, build_vit_tiny


class MAEPretrainModule(LightningModule):

    def __init__(
        self,
        arch: str = "vit_small",
        mask_ratio: float = 0.75,
        base_lr: float = 1.5e-4,
        weight_decay: float = 0.05,
        warmup_epochs: int = 10,
        max_epochs: int = 200,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        builders = {"vit_small": build_vit_small, "vit_tiny": build_vit_tiny}
        self.model: SentinelMAE = builders[arch](img_size=img_size, mask_ratio=mask_ratio)

    def forward(self, x: torch.Tensor) -> tuple:
        return self.model(x)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        loss, _, _ = self.model(batch)
        self.log("train/mae_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        loss, _, _ = self.model(batch)
        self.log("val/mae_loss", loss, prog_bar=True, sync_dist=True)

    def configure_optimizers(self) -> dict:
        hp = self.hparams
        # Layer-wise LR decay (outer layers get lower LR) — common MAE trick
        optimizer = AdamW(
            self._param_groups(),
            lr=hp.base_lr,
            weight_decay=hp.weight_decay,
            betas=(0.9, 0.95),
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=hp.max_epochs, eta_min=1e-6)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def _param_groups(self) -> list[dict]:
        decay_rate = 0.75
        n_layers = len(self.model.encoder_blocks)
        groups = []
        for i, blk in enumerate(self.model.encoder_blocks):
            lr_scale = decay_rate ** (n_layers - i - 1)
            groups.append({"params": blk.parameters(), "lr_scale": lr_scale})
        groups.append({"params": self.model.patch_embed.parameters(), "lr_scale": decay_rate ** n_layers})
        groups.append({"params": self.model.decoder_blocks.parameters()})
        groups.append({"params": [self.model.cls_token, self.model.mask_token]})
        return groups

    def on_train_epoch_end(self) -> None:
        # Save encoder checkpoint for downstream use
        if self.current_epoch % 25 == 0:
            ckpt_path = Path("checkpoints/mae") / f"epoch_{self.current_epoch:04d}.pt"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), ckpt_path)
