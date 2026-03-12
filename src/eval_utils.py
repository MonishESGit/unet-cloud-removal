"""Evaluation: metrics aggregation, reports, comparison plots (truth / pred / diff)."""
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import compute_metrics


def run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run model on loader; return aggregate metrics and per-sample metrics list."""
    model.eval()
    all_metrics: List[Dict[str, float]] = []
    with torch.no_grad():
        for inp, tgt, keys in loader:
            inp = inp.to(device)
            out = model(inp)
            out = out.cpu()
            tgt = tgt.cpu()
            for i in range(out.size(0)):
                m = compute_metrics(out[i : i + 1], tgt[i : i + 1])
                m["key"] = keys[i]
                all_metrics.append(m)
    # Aggregate
    agg = {}
    for k in ["psnr", "ssim", "mae", "rmse"]:
        vals = [m[k] for m in all_metrics]
        agg[k] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    return agg, all_metrics


def save_metrics_report(
    out_path: str,
    agg_metrics: Dict[str, float],
    per_sample: Optional[List[Dict[str, Any]]] = None,
    train_losses: Optional[List[float]] = None,
    val_losses: Optional[List[float]] = None,
):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Evaluation Report ===",
        "",
        "Aggregate metrics:",
        f"  PSNR:  {agg_metrics.get('psnr', 0):.4f} ± {agg_metrics.get('psnr_std', 0):.4f}",
        f"  SSIM:  {agg_metrics.get('ssim', 0):.4f} ± {agg_metrics.get('ssim_std', 0):.4f}",
        f"  MAE:   {agg_metrics.get('mae', 0):.6f} ± {agg_metrics.get('mae_std', 0):.6f}",
        f"  RMSE:  {agg_metrics.get('rmse', 0):.6f} ± {agg_metrics.get('rmse_std', 0):.6f}",
        "",
    ]
    if train_losses:
        lines.append(f"Training loss (last 10): {train_losses[-10:]}")
        lines.append("")
    if val_losses:
        lines.append(f"Validation loss (last 10): {val_losses[-10:]}")
        lines.append("")
    if per_sample:
        lines.append("Per-sample metrics (first 20):")
        for m in per_sample[:20]:
            lines.append(f"  {m.get('key', '')}: PSNR={m.get('psnr', 0):.3f} SSIM={m.get('ssim', 0):.3f}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def plot_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    out_path: str,
    dpi: int = 150,
):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train loss", color="C0")
    ax.plot(epochs, val_losses, label="Val loss", color="C1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.set_title("Training and validation loss")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_comparisons(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_samples: int,
    out_path: str,
    dpi: int = 150,
    band_to_show: int = 0,
):
    """For each of num_samples: subplot row = truth, predicted, difference (one band)."""
    model.eval()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    collected = []
    with torch.no_grad():
        for inp, tgt, keys in loader:
            inp = inp.to(device)
            out = model(inp).cpu()
            for i in range(inp.size(0)):
                if len(collected) >= num_samples:
                    break
                collected.append((tgt[i].numpy(), out[i].numpy(), keys[i]))
            if len(collected) >= num_samples:
                break
    n = len(collected)
    if n == 0:
        return
    cols = min(4, n)
    rows = 3  # truth, pred, diff
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    if cols == 1 and n == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    for j in range(cols):
        if j >= n:
            break
        truth, pred, key = collected[j]
        t = truth[band_to_show]
        p = pred[band_to_show]
        d = np.abs(t - p)
        vmin = min(t.min(), p.min())
        vmax = max(t.max(), p.max())
        axes[0, j].imshow(t, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"Truth\n{key[:30]}...")
        axes[0, j].axis("off")
        axes[1, j].imshow(p, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[1, j].set_title("Predicted")
        axes[1, j].axis("off")
        axes[2, j].imshow(d, cmap="hot")
        axes[2, j].set_title("|Diff|")
        axes[2, j].axis("off")
    for j in range(n, cols):
        for r in range(3):
            axes[r, j].axis("off")
    fig.suptitle("Truth vs Predicted vs Absolute Difference (one band)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def save_metrics_json(out_path: str, agg_metrics: Dict[str, float], per_sample: List[Dict[str, Any]]):
    import json
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"aggregate": agg_metrics, "per_sample": per_sample}, f, indent=2)
