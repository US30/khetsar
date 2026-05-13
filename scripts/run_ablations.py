"""
Ablation experiment runner.

Runs all ablations defined in configs/train/eval.yaml and collects results
into a comparison table saved to reports/metrics/ablations.json.

Each ablation trains from scratch with one parameter overridden, evaluates,
and stores the result. Parallelism = 1 (single GPU).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import yaml

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def run_training(config: str, override: str, ckpt_dir: str) -> int:
    cmd = [
        sys.executable, "-m", "ml.train.cli", "fit",
        f"--config={config}",
        f"--trainer.max_epochs=20",   # short ablation runs
        f"--trainer.callbacks[0].dirpath={ckpt_dir}",
    ]
    if override:
        for kv in override.split(" "):
            cmd.append(f"--{kv}")
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def run_evaluation(ckpt_dir: str, ablation_name: str) -> dict:
    best_ckpt = next(Path(ckpt_dir).glob("*.ckpt"), None)
    if not best_ckpt:
        return {"error": "no checkpoint found"}

    from ml.train.seg_module import SegFinetuneModule
    import torch
    from ml.data.sentinel_dataset import SentinelMultiTemporalDataset
    from torch.utils.data import DataLoader
    from sklearn.metrics import jaccard_score
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = SegFinetuneModule.load_from_checkpoint(str(best_ckpt), map_location=device)
    model = module.model.eval().to(device)

    ds = SentinelMultiTemporalDataset("data/processed/", split="val", max_t=8, augment=False)
    loader = DataLoader(ds, batch_size=4, num_workers=2, shuffle=False)

    all_preds, all_targets = [], []
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["imgs"].to(device))
            preds = logits.argmax(1).cpu().numpy()
            targets = batch["label"].numpy()
            mask = targets != 255
            all_preds.append(preds[mask])
            all_targets.append(targets[mask])

    preds_flat = np.concatenate(all_preds)
    targets_flat = np.concatenate(all_targets)
    miou = float(jaccard_score(targets_flat, preds_flat, average="macro", zero_division=0))
    return {"ablation": ablation_name, "val_mIoU": miou}


def main() -> None:
    with open("configs/train/eval.yaml") as f:
        cfg = yaml.safe_load(f)

    ablations = cfg.get("ablations", [])
    results = []
    base_dir = Path("checkpoints/ablations")

    # Baseline (full model)
    baseline_result = run_evaluation(str(Path("checkpoints/seg")), "baseline")
    results.append(baseline_result)
    log.info("Baseline: %s", baseline_result)

    for abl in ablations:
        name = abl["name"]
        override = abl.get("override", "")
        ckpt_dir = str(base_dir / name)
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

        log.info("Running ablation: %s", name)
        rc = run_training("configs/train/seg_finetune.yaml", override, ckpt_dir)
        if rc != 0:
            log.error("Training failed for ablation %s (rc=%d)", name, rc)
            results.append({"ablation": name, "error": f"training failed rc={rc}"})
            continue

        result = run_evaluation(ckpt_dir, name)
        results.append(result)
        log.info("Ablation %s: %s", name, result)

    out_path = Path("reports/metrics/ablations.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    log.info("Ablation results saved → %s", out_path)

    # Print comparison table
    print("\n--- Ablation Results ---")
    print(f"{'Name':<30} {'val_mIoU':>10}")
    print("-" * 42)
    for r in results:
        if "val_mIoU" in r:
            delta = r["val_mIoU"] - (results[0].get("val_mIoU", 0))
            sign = "+" if delta >= 0 else ""
            print(f"{r['ablation']:<30} {r['val_mIoU']:>8.4f}  ({sign}{delta:.4f})")
        else:
            print(f"{r['ablation']:<30}  {'ERROR':>10}")


if __name__ == "__main__":
    main()
