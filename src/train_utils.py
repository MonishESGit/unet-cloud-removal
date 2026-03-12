"""Training loop, checkpointing, early stopping, W&B logging."""
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = None,
    log_interval: int = 10,
    step_callback: Optional[Callable[[int, float], None]] = None,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for batch_idx, batch in enumerate(loader):
        inp, tgt, _ = batch
        inp, tgt = inp.to(device), tgt.to(device)
        optimizer.zero_grad()
        out = model(inp)
        loss = criterion(out, tgt)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n += inp.size(0)
        if step_callback and (batch_idx + 1) % log_interval == 0:
            step_callback(batch_idx + 1, loss.item())
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    for inp, tgt, _ in loader:
        inp, tgt = inp.to(device), tgt.to(device)
        out = model(inp)
        total_loss += criterion(out, tgt).item()
    return total_loss / max(len(loader), 1)


class EarlyStopping:
    def __init__(self, patience: int, mode: str = "min", delta: float = 0.0):
        self.patience = patience
        self.mode = mode  # min for loss, max for PSNR
        self.delta = delta
        self.counter = 0
        self.best = float("inf") if mode == "min" else float("-inf")

    def __call__(self, value: float) -> bool:
        if self.mode == "min":
            improved = value < (self.best - self.delta)
        else:
            improved = value > (self.best + self.delta)
        if improved:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    config: Optional[dict] = None,
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
    }
    if config is not None:
        state["config"] = config
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state


def save_best_model(path: str, model: nn.Module, config: Optional[dict] = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {"model_state_dict": model.state_dict()}
    if config is not None:
        state["config"] = config
    torch.save(state, path)


def load_best_model(path: str, model: nn.Module) -> dict:
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=True)
    return state
