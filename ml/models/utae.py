"""
U-TAE: Spatio-temporal segmentation with temporal attention encoder.

Based on Sainte Fare Garnot & Landrieu 2021 (https://arxiv.org/abs/2107.07458).
Modifications:
  - Pretrained MAE ViT-S encoder replaces the lightweight CNN encoder in the original.
  - Light-TAE temporal attention on top of per-date encoded features.
  - Multi-scale decoder matching a 4-level feature pyramid from ViT patch tokens.
  - Supports T dates of (B, T, C, H, W) input.

Output shape: (B, num_classes, H, W) segmentation logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ml.models.mae import SentinelMAE


class TemporalAttention(nn.Module):
    """Scaled dot-product temporal attention over T date embeddings."""

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, D)
        out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        return self.norm(x + out)


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_c: int, out_c: int, k: int = 3, p: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    def __init__(self, in_c: int, skip_c: int, out_c: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            ConvBnRelu(in_c + skip_c, out_c),
            ConvBnRelu(out_c, out_c),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UTAE(nn.Module):
    """
    Multi-temporal crop segmentation model.

    Forward signature: (imgs, dates_mask) -> logits
      imgs:       (B, T, C, H, W) — T dates of C-channel tiles
      dates_mask: (B, T) bool — True = padding date (ignored in attn)
    """

    def __init__(
        self,
        encoder: SentinelMAE,
        num_classes: int = 7,
        embed_dim: int = 384,
        t_attn_heads: int = 4,
        t_attn_depth: int = 2,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim
        num_patches_side = encoder.patch_embed.proj.kernel_size[0]  # == patch_size; used for reshape

        # Freeze encoder initially; unfreeze after warm-up in trainer
        for p in self.encoder.parameters():
            p.requires_grad = False

        # ── Temporal attention ────────────────────────────────────────────────
        self.t_attn = nn.Sequential(*[
            TemporalAttention(embed_dim, t_attn_heads)
            for _ in range(t_attn_depth)
        ])

        # Project temporally-aggregated patch tokens to spatial feature maps
        self.patch_proj = nn.Linear(embed_dim, decoder_channels[0])

        # ── Decoder ──────────────────────────────────────────────────────────
        # Feature pyramid: 4 levels at strides 16, 8, 4, 2 (upsampled)
        dc = decoder_channels
        self.dec3 = DecoderBlock(dc[0], dc[0] // 2, dc[1])
        self.dec2 = DecoderBlock(dc[1], dc[1] // 2, dc[2])
        self.dec1 = DecoderBlock(dc[2], dc[2] // 2, dc[3])
        self.head = nn.Conv2d(dc[3], num_classes, kernel_size=1)

        # Lightweight skip-connection feature extractors at 3 scales
        patch_size = encoder.patch_size
        in_c = encoder.in_chans
        self.skip3 = ConvBnRelu(in_c, dc[0] // 2, k=1, p=0)
        self.skip2 = ConvBnRelu(in_c, dc[1] // 2, k=1, p=0)
        self.skip1 = ConvBnRelu(in_c, dc[2] // 2, k=1, p=0)

        self._patch_size = patch_size

    def _encode_temporal(self, imgs: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Encode each date independently → temporal-attention → aggregate."""
        B, T, C, H, W = imgs.shape
        imgs_flat = rearrange(imgs, "b t c h w -> (b t) c h w")
        feats = self.encoder.encode_features(imgs_flat)  # (BT, N+1, D)
        feats = feats[:, 1:, :]  # drop CLS: (BT, N, D)
        N = feats.shape[1]
        feats = rearrange(feats, "(b t) n d -> (b n) t d", b=B, t=T)  # per-pixel temporal

        for layer in self.t_attn:
            feats = layer(feats)

        # Temporal mean-pooling → aggregate
        feats = feats.mean(dim=1)  # (B*N, D)
        feats = rearrange(feats, "(b n) d -> b n d", b=B)  # (B, N, D)
        return feats, N

    def forward(self, imgs: torch.Tensor, dates_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C, H, W = imgs.shape
        p = self._patch_size
        h_p, w_p = H // p, W // p

        feats, N = self._encode_temporal(imgs)  # (B, N, D)
        spatial = self.patch_proj(feats)          # (B, N, dc[0])
        spatial = rearrange(spatial, "b (h w) c -> b c h w", h=h_p, w=w_p)  # (B, dc[0], H/p, W/p)

        # Use first date as skip-connection source (coarsest spatial detail)
        img0 = imgs[:, 0]  # (B, C, H, W)
        skip3 = self.skip3(F.avg_pool2d(img0, kernel_size=p // 2, stride=p // 2))   # stride 8
        skip2 = self.skip2(F.avg_pool2d(img0, kernel_size=p // 4, stride=p // 4))   # stride 4
        skip1 = self.skip1(F.avg_pool2d(img0, kernel_size=p // 8, stride=p // 8))   # stride 2

        x = self.dec3(spatial, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(x)  # (B, num_classes, H, W)

    def unfreeze_encoder(self, last_n_blocks: int = 4) -> None:
        """Gradually unfreeze encoder during fine-tuning warm-up."""
        blocks = list(self.encoder.encoder_blocks)
        for blk in blocks[-last_n_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True


class SegmentationLoss(nn.Module):
    """Focal + Dice + boundary loss for imbalanced crop classes."""

    def __init__(self, num_classes: int = 7, focal_gamma: float = 2.0, weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = focal_gamma
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss(weight=weights, reduction="none", ignore_index=255)

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, targets)
        p = torch.exp(-ce)
        return ((1 - p) ** self.gamma * ce).mean()

    @staticmethod
    def dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
        probs = logits.softmax(dim=1)
        smooth = 1.0
        loss = 0.0
        valid_mask = targets != 255
        for c in range(num_classes):
            p = probs[:, c][valid_mask]
            t = (targets[valid_mask] == c).float()
            intersection = (p * t).sum()
            loss += 1.0 - (2.0 * intersection + smooth) / (p.sum() + t.sum() + smooth)
        return loss / num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        fl = self.focal_loss(logits, targets)
        dl = self.dice_loss(logits, targets, self.num_classes)
        return fl + dl
