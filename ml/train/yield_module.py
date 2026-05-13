"""PyTorch Lightning module for yield ensemble fine-tuning."""

from __future__ import annotations

import torch
import torchmetrics
from lightning import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ml.models.mae import build_vit_small
from ml.models.yield_head import YieldEnsemble, YieldLoss, pool_district_features


class YieldFinetuneModule(LightningModule):

    def __init__(
        self,
        seg_checkpoint: str | None = None,
        n_members: int = 5,
        in_dim: int = 384,
        base_lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # Load frozen seg encoder for feature extraction
        if seg_checkpoint:
            from ml.train.seg_module import SegFinetuneModule
            seg_module = SegFinetuneModule.load_from_checkpoint(seg_checkpoint, map_location="cpu")
            self.encoder = seg_module.model.encoder
        else:
            self.encoder = build_vit_small()

        # Freeze encoder — yield head only trains the MLP ensemble
        for p in self.encoder.parameters():
            p.requires_grad = False

        self.yield_model = YieldEnsemble(in_dim=in_dim, n_members=n_members)
        self.criterion = YieldLoss(delta=200.0)

        self.train_mae = torchmetrics.MeanAbsoluteError()
        self.val_mae = torchmetrics.MeanAbsoluteError()

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.yield_model(features)

    def _extract_features(self, imgs: torch.Tensor, crop_map: torch.Tensor, crop_class: int = 1) -> torch.Tensor:
        """Extract district-level pooled features from seg encoder."""
        with torch.no_grad():
            # Use first date, extract patch features and reshape to spatial
            feats = self.encoder.encode_features(imgs[:, 0])  # (B, N+1, D)
            patch_feats = feats[:, 1:, :]  # (B, N, D)
            p = self.encoder.patch_size
            H = W = int(patch_feats.shape[1] ** 0.5)
            patch_feats = patch_feats.permute(0, 2, 1).reshape(patch_feats.shape[0], -1, H, W)  # (B, D, H, W)

        # Pool over predicted dominant crop pixels
        pooled = pool_district_features(patch_feats, crop_map, crop_class)  # (B, D)
        return pooled

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        feats = self._extract_features(batch["imgs"], batch.get("pred_crop_map", batch["label"]))
        mean, std = self.yield_model(feats)
        targets = batch["yield_kg_ha"].float()
        loss = self.criterion(mean, std, targets)
        self.train_mae(mean, targets)
        self.log("train/yield_loss", loss, prog_bar=True, on_epoch=True)
        self.log("train/yield_mae", self.train_mae, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        feats = self._extract_features(batch["imgs"], batch.get("pred_crop_map", batch["label"]))
        mean, std = self.yield_model(feats)
        targets = batch["yield_kg_ha"].float()
        loss = self.criterion(mean, std, targets)
        self.val_mae(mean, targets)
        self.log("val/yield_loss", loss, sync_dist=True)
        self.log("val/mae", self.val_mae, prog_bar=True, sync_dist=True)

    def configure_optimizers(self) -> dict:
        hp = self.hparams
        optimizer = AdamW(self.yield_model.parameters(), lr=hp.base_lr, weight_decay=hp.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=hp.max_epochs, eta_min=1e-6)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
