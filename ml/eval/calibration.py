"""
Calibration evaluation for the yield ensemble.

Computes:
  - Expected Calibration Error (ECE)
  - 90% CI coverage
  - Reliability diagram (saved as PNG)
  - Temperature scaling optimisation on held-out val set
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize_scalar

log = logging.getLogger(__name__)


def expected_calibration_error(
    means: np.ndarray,
    stds: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE for Gaussian predictive distributions."""
    from scipy.stats import norm
    ece = 0.0
    levels = np.linspace(0.05, 0.95, n_bins)
    for level in levels:
        z = norm.ppf((1 + level) / 2)
        in_ci = np.abs(targets - means) <= z * stds
        ece += np.abs(in_ci.mean() - level)
    return float(ece / n_bins)


def ci_coverage(means: np.ndarray, stds: np.ndarray, targets: np.ndarray, confidence: float = 0.90) -> float:
    from scipy.stats import norm
    z = norm.ppf((1 + confidence) / 2)
    within = (np.abs(targets - means) <= z * stds).mean()
    return float(within)


def reliability_diagram(
    means: np.ndarray,
    stds: np.ndarray,
    targets: np.ndarray,
    out_path: str = "reports/plots/calibration_curve.png",
    n_levels: int = 20,
) -> None:
    from scipy.stats import norm
    levels = np.linspace(0.05, 0.95, n_levels)
    observed = []
    for level in levels:
        z = norm.ppf((1 + level) / 2)
        observed.append((np.abs(targets - means) <= z * stds).mean())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.5)
    ax.plot(levels, observed, "b-o", markersize=5, label="Model")
    ax.fill_between(levels, levels, observed, alpha=0.15, color="red")
    ax.set_xlabel("Expected confidence level")
    ax.set_ylabel("Observed coverage")
    ax.set_title("Reliability Diagram — Yield Ensemble")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved calibration curve → %s", out_path)


def optimise_temperature(
    yield_model: object,
    val_loader: object,
    encoder: object,
    device: torch.device,
) -> float:
    """
    Find the optimal temperature scaling factor by minimising NLL on val set.
    Updates yield_model.log_temperature in-place.
    """
    all_means, all_stds, all_targets = [], [], []

    yield_model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            feats = encoder.encode_features(batch["imgs"][:, 0].to(device))[:, 0]
            preds = torch.stack([m(feats) for m in yield_model.members], dim=-1)
            all_means.append(preds.mean(-1).cpu().numpy())
            all_stds.append(preds.std(-1).cpu().numpy())
            all_targets.append(batch["yield_kg_ha"].numpy())

    means = np.concatenate(all_means)
    stds = np.concatenate(all_stds)
    targets = np.concatenate(all_targets)

    def nll(log_temp: float) -> float:
        scaled_std = stds * np.exp(log_temp)
        return float(0.5 * np.mean(((targets - means) / scaled_std) ** 2 + np.log(scaled_std)))

    result = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    optimal_log_temp = float(result.x)
    log.info("Optimal log_temperature=%.4f (T=%.4f, NLL=%.4f)",
             optimal_log_temp, np.exp(optimal_log_temp), result.fun)

    with torch.no_grad():
        yield_model.log_temperature.fill_(optimal_log_temp)

    return optimal_log_temp


def run_calibration_eval(
    yield_checkpoint: str,
    seg_checkpoint: str,
    val_loader: object,
    out_dir: str = "reports/metrics",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from ml.train.yield_module import YieldFinetuneModule
    module = YieldFinetuneModule.load_from_checkpoint(yield_checkpoint, map_location=device)
    yield_model = module.yield_model.eval().to(device)
    encoder = module.encoder.eval().to(device)

    optimise_temperature(yield_model, val_loader, encoder, device)

    all_means, all_stds, all_targets = [], [], []
    with torch.inference_mode():
        for batch in val_loader:
            feats = encoder.encode_features(batch["imgs"][:, 0].to(device))[:, 0]
            mean, std = yield_model(feats)
            all_means.extend(mean.cpu().numpy().tolist())
            all_stds.extend(std.cpu().numpy().tolist())
            all_targets.extend(batch["yield_kg_ha"].numpy().tolist())

    means = np.array(all_means)
    stds = np.array(all_stds)
    targets = np.array(all_targets)

    ece = expected_calibration_error(means, stds, targets)
    coverage_90 = ci_coverage(means, stds, targets, confidence=0.90)
    reliability_diagram(means, stds, targets)

    results = {"ECE": ece, "CI_coverage_90": coverage_90,
               "optimal_temperature": float(yield_model.log_temperature.exp().item())}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "calibration.json").write_text(json.dumps(results, indent=2))
    log.info("Calibration: ECE=%.4f  CI-90=%.3f", ece, coverage_90)
    return results
