"""Atomic, resumable checkpoints."""

from pathlib import Path

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from cifar10.config import Config
from cifar10.contracts import Stats


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    epoch: int,
    best_val_accuracy: float,
    best_epoch: int,
    config: Config,
    stats: Stats,
) -> None:
    raise NotImplementedError


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    restore_rng: bool = False,
) -> dict:
    """Restore state into the given objects and return the whole checkpoint dict."""
    raise NotImplementedError
