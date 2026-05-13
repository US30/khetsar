"""Unit tests for ML model shapes and forward passes (CPU, no data required)."""

import pytest
import torch

from ml.models.mae import build_vit_small, build_vit_tiny
from ml.models.utae import UTAE, SegmentationLoss
from ml.models.yield_head import YieldEnsemble, pool_district_features
from ml.models.change_detection import SiameseChangeDetector


@pytest.fixture
def vit_tiny():
    return build_vit_tiny(img_size=64, mask_ratio=0.75)  # tiny spatial for speed


@pytest.fixture
def vit_small():
    return build_vit_small(img_size=64)


class TestMAE:
    def test_forward_returns_loss(self, vit_tiny):
        imgs = torch.randn(2, 12, 64, 64)
        loss, pred, mask = vit_tiny(imgs)
        assert loss.ndim == 0
        assert loss.item() > 0
        assert pred.shape[0] == 2

    def test_encode_features_shape(self, vit_tiny):
        imgs = torch.randn(2, 12, 64, 64)
        feats = vit_tiny.encode_features(imgs)
        n_patches = (64 // 16) ** 2
        assert feats.shape == (2, n_patches + 1, 192)  # vit_tiny embed_dim=192

    def test_mask_ratio(self, vit_tiny):
        imgs = torch.randn(1, 12, 64, 64)
        _, mask, _ = vit_tiny(imgs)
        n_patches = (64 // 16) ** 2
        masked_frac = mask.float().mean().item()
        assert abs(masked_frac - 0.75) < 0.15


class TestUTAE:
    def test_forward_shape(self, vit_tiny):
        model = UTAE(vit_tiny, num_classes=7)
        imgs = torch.randn(2, 4, 12, 64, 64)  # B=2, T=4
        logits = model(imgs)
        assert logits.shape == (2, 7, 64, 64)

    def test_seg_loss(self):
        criterion = SegmentationLoss(num_classes=7)
        logits = torch.randn(2, 7, 64, 64)
        targets = torch.randint(0, 7, (2, 64, 64))
        loss = criterion(logits, targets)
        assert loss.item() > 0

    def test_ignore_index(self):
        criterion = SegmentationLoss(num_classes=7)
        logits = torch.randn(2, 7, 64, 64)
        targets = torch.full((2, 64, 64), 255)  # all ignore
        loss = criterion(logits, targets)
        assert torch.isfinite(loss)


class TestYieldHead:
    def test_ensemble_output_shapes(self):
        model = YieldEnsemble(in_dim=64, n_members=3)
        feats = torch.randn(4, 64)
        mean, std = model(feats)
        assert mean.shape == (4,)
        assert std.shape == (4,)
        assert (std > 0).all()

    def test_pool_district_features(self):
        feats = torch.randn(2, 64, 16, 16)
        crop_mask = torch.randint(0, 7, (2, 16, 16))
        pooled = pool_district_features(feats, crop_mask, crop_class=0)
        assert pooled.shape == (2, 64)

    def test_predict_ci(self):
        model = YieldEnsemble(in_dim=32, n_members=5)
        feats = torch.randn(3, 32)
        ci = model.predict_with_ci(feats, confidence=0.95)
        assert (ci["upper"] >= ci["mean"]).all()
        assert (ci["lower"] <= ci["mean"]).all()


class TestChangeDetection:
    def test_forward_shape(self, vit_tiny):
        model = SiameseChangeDetector(vit_tiny, num_change_types=3)
        t1 = torch.randn(2, 12, 64, 64)
        t2 = torch.randn(2, 12, 64, 64)
        binary, types = model(t1, t2)
        assert binary.shape == (2, 64, 64)
        assert types.shape == (2, 3, 64, 64)
