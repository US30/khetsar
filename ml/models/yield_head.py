"""
Yield regression head with deep ensembles + temperature scaling.

Trains 5 independent MLP regressors on district-level pooled features.
Uncertainty estimate = std across ensemble members.
Calibration via temperature scaling on held-out set.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class YieldMLP(nn.Module):
    """Single ensemble member — lightweight MLP on pooled spatial features."""

    def __init__(self, in_dim: int = 384, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class YieldEnsemble(nn.Module):
    """
    Deep ensemble of N YieldMLPs.

    Forward:
      features: (B, D) — district-level pooled patch features from the seg encoder
      Returns: mean (B,), std (B,) in kg/ha
    """

    def __init__(self, in_dim: int = 384, n_members: int = 5, temperature: float = 1.0) -> None:
        super().__init__()
        self.members = nn.ModuleList([YieldMLP(in_dim) for _ in range(n_members)])
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([m(features) for m in self.members], dim=-1)  # (B, N)
        mean = preds.mean(dim=-1)
        # Calibrate uncertainty with learned temperature
        std = preds.std(dim=-1) * self.log_temperature.exp()
        return mean, std

    def predict_with_ci(self, features: torch.Tensor, confidence: float = 0.9) -> dict[str, torch.Tensor]:
        mean, std = self(features)
        z = {0.9: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.96)
        return {"mean": mean, "std": std, "lower": mean - z * std, "upper": mean + z * std}


class YieldLoss(nn.Module):
    """Huber + negative-log-likelihood over ensemble distribution."""

    def __init__(self, delta: float = 100.0) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, mean: torch.Tensor, std: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        huber = F.huber_loss(mean, targets, delta=self.delta)
        nll = 0.5 * ((targets - mean) / std.clamp(min=1e-3)).pow(2) + std.clamp(min=1e-3).log()
        return huber + 0.1 * nll.mean()


def pool_district_features(
    patch_features: torch.Tensor,
    crop_mask: torch.Tensor,
    crop_class: int,
) -> torch.Tensor:
    """
    Weakly supervised pooling: average encoder features over predicted crop pixels.

    patch_features: (B, D, H, W)
    crop_mask:      (B, H, W) — predicted class from U-TAE (0-indexed)
    crop_class:     which crop class to pool over (e.g. 0 = wheat)
    Returns:        (B, D)
    """
    mask = (crop_mask == crop_class).float().unsqueeze(1)  # (B, 1, H, W)
    masked = patch_features * mask  # (B, D, H, W)
    count = mask.sum(dim=(2, 3)).clamp(min=1)  # (B, 1)
    pooled = masked.sum(dim=(2, 3)) / count  # (B, D)
    return pooled
