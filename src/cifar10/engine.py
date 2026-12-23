"""Optimizer, schedule and single-epoch train/eval loops."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from cifar10.config import Config
from cifar10.contracts import EpochMetrics


def build_optimizer(model: nn.Module, config: Config) -> torch.optim.SGD:
    raise NotImplementedError


def build_scheduler(
    optimizer: Optimizer, config: Config, steps_per_epoch: int
) -> torch.optim.lr_scheduler.OneCycleLR:
    raise NotImplementedError


def train_one_epoch(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    label_smoothing: float = 0.0,
) -> EpochMetrics:
    raise NotImplementedError


def evaluate(
    model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]]
) -> EpochMetrics:
    raise NotImplementedError
