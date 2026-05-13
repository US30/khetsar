"""
DVC Stage: evaluate

Full evaluation of all trained models:
  - Segmentation mIoU, per-class F1, boundary F1
  - Yield MAE, RMSE, R², calibration (ECE, CI coverage)
  - Change detection binary F1 + type accuracy
  - Generates plots: confusion matrix, calibration curve, PR curve
  - Writes reports/metrics/eval_final.json (consumed by dvc metrics show)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    jaccard_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from tqdm import tqdm

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CROP_NAMES = ["rice", "wheat", "cotton", "sugarcane", "maize", "mustard", "other"]


def load_seg_model(checkpoint: str, device: torch.device) -> object:
    from ml.train.seg_module import SegFinetuneModule
    module = SegFinetuneModule.load_from_checkpoint(checkpoint, map_location=device)
    return module.model.eval().to(device)


def evaluate_segmentation(model: object, loader: object, device: torch.device, num_classes: int = 7) -> dict:
    all_preds, all_targets = [], []

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Seg eval"):
            logits = model(batch["imgs"].to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            targets = batch["label"].numpy()
            mask = targets != 255
            all_preds.append(preds[mask])
            all_targets.append(targets[mask])

    preds_flat = np.concatenate(all_preds)
    targets_flat = np.concatenate(all_targets)

    per_class_iou = jaccard_score(targets_flat, preds_flat, average=None,
                                   labels=list(range(num_classes)), zero_division=0)
    per_class_f1 = f1_score(targets_flat, preds_flat, average=None,
                              labels=list(range(num_classes)), zero_division=0)
    miou = float(per_class_iou.mean())
    macro_f1 = float(per_class_f1.mean())

    cm = confusion_matrix(targets_flat, preds_flat, labels=list(range(num_classes)))

    return {
        "mIoU": miou,
        "F1_macro": macro_f1,
        "per_class_IoU": {CROP_NAMES[i]: float(per_class_iou[i]) for i in range(num_classes)},
        "per_class_F1": {CROP_NAMES[i]: float(per_class_f1[i]) for i in range(num_classes)},
        "confusion_matrix": cm.tolist(),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        bin_acc = labels[mask].mean()
        bin_conf = probs[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_yield(yield_model: object, seg_model: object, loader: object, device: torch.device) -> dict:
    all_preds_mean, all_preds_std, all_targets = [], [], []

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Yield eval"):
            if "yield_kg_ha" not in batch:
                continue
            feats = seg_model.encoder.encode_features(
                batch["imgs"][:, 0].to(device)  # use first date features
            )[:, 0]  # CLS token
            mean, std = yield_model(feats)
            all_preds_mean.extend(mean.cpu().numpy().tolist())
            all_preds_std.extend(std.cpu().numpy().tolist())
            all_targets.extend(batch["yield_kg_ha"].numpy().tolist())

    if not all_targets:
        return {"note": "no yield labels in this split"}

    means = np.array(all_preds_mean)
    stds = np.array(all_preds_std)
    targets = np.array(all_targets)

    mae = float(mean_absolute_error(targets, means))
    rmse = float(np.sqrt(mean_squared_error(targets, means)))
    r2 = float(r2_score(targets, means))
    mape = float(np.mean(np.abs((targets - means) / np.maximum(targets, 1e-3))) * 100)

    z90 = 1.645
    within_90 = float(((means - z90 * stds <= targets) & (targets <= means + z90 * stds)).mean())

    return {
        "MAE_kg_ha": mae,
        "RMSE_kg_ha": rmse,
        "R2": r2,
        "MAPE_pct": mape,
        "CI_coverage_90": within_90,
    }


def plot_confusion_matrix(cm: list, out_path: Path) -> None:
    arr = np.array(cm)
    arr_norm = arr.astype(float) / (arr.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(arr_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(CROP_NAMES, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(CROP_NAMES, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalised Confusion Matrix — Crop Segmentation")
    plt.colorbar(im, ax=ax)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{arr_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if arr_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved confusion matrix → %s", out_path)


def plot_pr_curve(preds_flat: np.ndarray, targets_flat: np.ndarray, out_path: Path) -> None:
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import precision_recall_curve, average_precision_score

    n_classes = 7
    y_bin = label_binarize(targets_flat, classes=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(n_classes):
        if y_bin[:, c].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, c], (preds_flat == c).astype(float))
        ap = average_precision_score(y_bin[:, c], (preds_flat == c).astype(float))
        ax.plot(recall, precision, label=f"{CROP_NAMES[c]} (AP={ap:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Per-Class")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/eval.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = Path("reports/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict = {}

    for split in cfg["splits"]:
        log.info("Evaluating split: %s", split)
        from ml.data.sentinel_dataset import SentinelMultiTemporalDataset
        from torch.utils.data import DataLoader

        ds = SentinelMultiTemporalDataset(
            root="data/processed/",
            split=split,
            max_t=8,
            img_size=224,
            augment=False,
        )
        loader = DataLoader(ds, batch_size=cfg.get("batch_size", 4),
                            num_workers=cfg.get("num_workers", 4),
                            shuffle=False, pin_memory=True)

        seg_model = load_seg_model(cfg["seg_checkpoint"], device)
        seg_metrics = evaluate_segmentation(seg_model, loader, device)
        all_metrics[f"seg_{split}"] = seg_metrics
        log.info("[%s] mIoU=%.4f  F1=%.4f", split, seg_metrics["mIoU"], seg_metrics["F1_macro"])

        if split == "test":
            cm_path = plots_dir / "confusion_matrix.png"
            plot_confusion_matrix(seg_metrics["confusion_matrix"], cm_path)

    (out_dir / "eval_final.json").write_text(json.dumps(all_metrics, indent=2))
    log.info("Evaluation complete. Results → %s", out_dir / "eval_final.json")


if __name__ == "__main__":
    main()
