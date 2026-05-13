"""
Bi-temporal Siamese change detection head.

Shares the MAE encoder backbone with the U-TAE segmentation model.
Inputs: two single-date tiles (t1, t2) of shape (B, C, H, W).
Output: per-pixel binary change map (B, 1, H, W) + change type logits (B, 3, H, W).

Change types: 0=no-change, 1=gain (new crop/vegetation), 2=loss (harvest/clearing).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ml.models.mae import SentinelMAE


class DifferenceModule(nn.Module):
    """Feature differencing + change decoder."""

    def __init__(self, embed_dim: int = 384, out_channels: int = 3) -> None:
        super().__init__()
        # Concat-diff-concat to capture both abs diff and original features
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
        )
        self.proj = nn.Linear(embed_dim // 2, out_channels)
        self.binary_proj = nn.Linear(embed_dim // 2, 1)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = torch.abs(f1 - f2)
        x = torch.cat([f1, f2, diff], dim=-1)
        x = self.fuse(x)
        return self.binary_proj(x).squeeze(-1), self.proj(x)


class SiameseChangeDetector(nn.Module):
    """
    Siamese change detection — shared-weight encoder, difference decoder.

    Forward: (t1, t2) -> (binary_logits, type_logits)
      binary_logits: (B, H, W) — BCE target (is there change?)
      type_logits:   (B, 3, H, W) — CrossEntropy target (change type)
    """

    def __init__(self, encoder: SentinelMAE, num_change_types: int = 3) -> None:
        super().__init__()
        self.encoder = encoder
        self.diff_module = DifferenceModule(encoder.embed_dim, num_change_types)

        for p in self.encoder.parameters():
            p.requires_grad = False

    def _get_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.encode_features(x)  # (B, N+1, D)
        return feats[:, 1:, :]  # drop CLS: (B, N, D)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = t1.shape
        p = self.encoder.patch_size
        h_p, w_p = H // p, W // p

        f1 = self._get_patch_features(t1)  # (B, N, D)
        f2 = self._get_patch_features(t2)

        binary, types = self.diff_module(f1, f2)  # (B, N) and (B, N, 3)
        binary = rearrange(binary, "b (h w) -> b h w", h=h_p, w=w_p)
        types = rearrange(types, "b (h w) c -> b c h w", h=h_p, w=w_p)

        # Upsample to original resolution
        binary = F.interpolate(binary.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
        types = F.interpolate(types, size=(H, W), mode="bilinear", align_corners=False)
        return binary, types


class ChangeLoss(nn.Module):
    """Binary BCE + weighted CE for imbalanced change-type detection."""

    def __init__(self, change_weight: float = 3.0) -> None:
        super().__init__()
        self.change_weight = change_weight

    def forward(
        self,
        binary_logits: torch.Tensor,
        type_logits: torch.Tensor,
        binary_targets: torch.Tensor,
        type_targets: torch.Tensor,
    ) -> torch.Tensor:
        # Up-weight positive change pixels (rare)
        pos_weight = torch.tensor([self.change_weight], device=binary_logits.device)
        bce = F.binary_cross_entropy_with_logits(binary_logits, binary_targets.float(), pos_weight=pos_weight)
        ce = F.cross_entropy(type_logits, type_targets, ignore_index=255)
        return bce + 0.5 * ce
