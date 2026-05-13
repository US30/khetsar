"""
Masked Autoencoder for Sentinel-1/2 multi-modal tiles.

Architecture follows He et al. 2022 (MAE) with modifications:
  - Input: (B, C, H, W) where C = 12 (S2 10-band + S1 VV/VH)
  - Backbone: ViT-S/16 encoder (21M params, fits 8 GB VRAM with AMP)
  - Decoder: lightweight 4-block ViT decoder (scratch tokens for masked patches)
  - 75% masking ratio; reconstruction in pixel space (L2 on masked patches only)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange
from timm.models.vision_transformer import Block


class PatchEmbed(nn.Module):
    """Image → patch embeddings with arbitrary in_chans."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 12, embed_dim: int = 384) -> None:
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(self.proj(x), "b c h w -> b (h w) c")


class SentinelMAE(nn.Module):
    """ViT-S/16 MAE for 12-channel Sentinel multi-modal tiles."""

    IN_CHANS = 12  # S2 bands 2-12 (10) + S1 VV, VH (2)

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = IN_CHANS,
        embed_dim: int = 384,      # ViT-S
        depth: int = 12,
        num_heads: int = 6,
        decoder_embed_dim: int = 192,
        decoder_depth: int = 4,
        decoder_num_heads: int = 3,
        mask_ratio: float = 0.75,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.in_chans = in_chans

        # ── Encoder ──────────────────────────────────────────────────────────
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)

        self.encoder_blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(depth)
        ])
        self.encoder_norm = norm_layer(embed_dim)

        # ── Decoder ──────────────────────────────────────────────────────────
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self._init_pos_embed()
        self.apply(self._init_module_weights)

    def _init_pos_embed(self) -> None:
        num_patches = self.patch_embed.num_patches
        grid_size = int(num_patches ** 0.5)

        def sincos_2d(grid_size: int, embed_dim: int) -> torch.Tensor:
            grid = torch.arange(grid_size, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(grid, grid, indexing="ij")
            pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=1)
            half = embed_dim // 4
            freq = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
            angles = pos.unsqueeze(-1) * freq.unsqueeze(0).unsqueeze(0)
            angles = rearrange(angles, "n two f -> n (two f)")
            emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
            return emb

        pe = sincos_2d(grid_size, self.pos_embed.shape[-1])
        self.pos_embed.data[:, 1:, :].copy_(pe.unsqueeze(0))
        self.decoder_pos_embed.data[:, 1:, :].copy_(pe[:, : self.decoder_pos_embed.shape[-1]].unsqueeze(0))

    @staticmethod
    def _init_module_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    # ── Random masking ────────────────────────────────────────────────────────

    def random_mask(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (visible_tokens, mask, restore_ids)."""
        B, N, D = x.shape
        keep = int(N * (1 - self.mask_ratio))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)

        ids_keep = ids_shuffle[:, :keep]
        x_visible = x.gather(1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=x.device)
        mask.scatter_(1, ids_keep, 0.0)  # 0 = visible, 1 = masked
        return x_visible, mask, ids_restore

    # ── Forward ───────────────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        x, mask, ids_restore = self.random_mask(x)

        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.encoder_blocks:
            x = blk(x)
        x = self.encoder_norm(x)
        return x, mask, ids_restore

    def decode(self, latent: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(latent)
        B, N_vis_plus_cls, D = x.shape
        N_vis = N_vis_plus_cls - 1
        N = ids_restore.shape[1]

        mask_tokens = self.mask_token.expand(B, N - N_vis, -1)
        x_no_cls = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_no_cls = x_no_cls.gather(1, ids_restore.unsqueeze(-1).expand(-1, -1, D))

        x = torch.cat([x[:, :1, :], x_no_cls], dim=1)
        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        return self.decoder_pred(x[:, 1:, :])  # drop cls

    def forward(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent, mask, ids_restore = self.encode(imgs)
        pred = self.decode(latent, ids_restore)
        loss = self._reconstruction_loss(imgs, pred, mask)
        return loss, pred, mask

    def _reconstruction_loss(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        target = rearrange(imgs, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=p, p2=p)
        # per-patch normalisation (optional, stabilises training)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()
        loss = ((pred - target) ** 2).mean(dim=-1)
        # average only over masked patches
        return (loss * mask).sum() / mask.sum()

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """Inference-time: return CLS + patch features (no masking)."""
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.encoder_blocks:
            x = blk(x)
        return self.encoder_norm(x)


def build_vit_small(**kwargs: object) -> SentinelMAE:
    return SentinelMAE(embed_dim=384, depth=12, num_heads=6,
                       decoder_embed_dim=192, decoder_depth=4, decoder_num_heads=3, **kwargs)


def build_vit_tiny(**kwargs: object) -> SentinelMAE:
    """Fallback for <8 GB VRAM or large batch ablations."""
    return SentinelMAE(embed_dim=192, depth=12, num_heads=3,
                       decoder_embed_dim=96, decoder_depth=4, decoder_num_heads=3, **kwargs)
