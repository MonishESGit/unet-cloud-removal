"""Evaluation metrics: PSNR, SSIM, MAE, RMSE."""
from typing import Dict

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """Per-sample PSNR (dB). pred/target (B, C, H, W)."""
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    return 10 * torch.log10(max_val ** 2 / mse)


def ssim_per_channel(pred: torch.Tensor, target: torch.Tensor, C: float = 1.0) -> torch.Tensor:
    """Simple SSIM-like (mean over spatial). For full SSIM use torchmetrics or skimage."""
    mu_p = pred.mean(dim=(2, 3))
    mu_t = target.mean(dim=(2, 3))
    sig_p = pred.var(dim=(2, 3)) + 1e-8
    sig_t = target.var(dim=(2, 3)) + 1e-8
    sig_pt = (pred * target).mean(dim=(2, 3)) - mu_p * mu_t
    c1 = C ** 2
    c2 = C ** 2
    num = (2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)
    den = (mu_p ** 2 + mu_t ** 2 + c1) * (sig_p + sig_t + c2)
    return (num / den).mean(dim=1)


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target), dim=(1, 2, 3))


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2, dim=(1, 2, 3)))


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """pred/target (B, C, H, W). Returns dict of scalar means."""
    pred = pred.detach()
    target = target.detach()
    return {
        "psnr": float(psnr(pred, target).mean().item()),
        "ssim": float(ssim_per_channel(pred, target).mean().item()),
        "mae": float(mae(pred, target).mean().item()),
        "rmse": float(rmse(pred, target).mean().item()),
    }
