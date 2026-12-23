"""Optimizer, schedule and single-epoch train/eval loops."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from cifar10.config import Config
from cifar10.contracts import EpochMetrics


def build_optimizer(model: nn.Module, config: Config) -> torch.optim.SGD:
    """Nesterov SGD; weight decay only on params with ndim > 1."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {
            "params": [p for p in params if p.ndim > 1],
            "weight_decay": config.weight_decay,
        },
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.SGD(
        groups, lr=config.max_lr, momentum=config.momentum, nesterov=True
    )


def build_scheduler(
    optimizer: Optimizer, config: Config, steps_per_epoch: int
) -> torch.optim.lr_scheduler.OneCycleLR:
    """Cosine one-cycle schedule, stepped once per batch."""
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.max_lr,
        total_steps=config.epochs * steps_per_epoch,
        pct_start=config.pct_start,
        anneal_strategy="cos",
    )


def _totals(loss_sum: Tensor, correct: Tensor, num_samples: int) -> EpochMetrics:
    if num_samples == 0:
        raise ValueError("no batches to iterate over")
    return EpochMetrics(
        loss=loss_sum.item() / num_samples,
        accuracy=correct.item() / num_samples,
        num_samples=num_samples,
    )


def _check_shapes(x: Tensor, logits: Tensor) -> None:
    assert logits.shape == (x.shape[0], 10), f"bad logits shape {logits.shape}"


def train_one_epoch(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    label_smoothing: float = 0.0,
) -> EpochMetrics:
    """One training pass; raises FloatingPointError before a non-finite step."""
    model.train()
    loss_sum = correct = None
    num_samples = 0
    for x, y in batches:
        assert x.shape[1:] == (3, 32, 32), f"bad input shape {x.shape}"
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        _check_shapes(x, logits)
        loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss: {loss.item()}")
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm: {grad_norm.item()}")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        batch_loss = loss.detach() * len(y)
        batch_correct = (logits.detach().argmax(dim=1) == y).sum()
        loss_sum = batch_loss if loss_sum is None else loss_sum + batch_loss
        correct = batch_correct if correct is None else correct + batch_correct
        num_samples += len(y)
    return _totals(loss_sum, correct, num_samples)


@torch.inference_mode()
def evaluate(
    model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]]
) -> EpochMetrics:
    """Plain cross-entropy and accuracy in eval mode."""
    model.eval()
    loss_sum = correct = None
    num_samples = 0
    for x, y in batches:
        assert x.shape[1:] == (3, 32, 32), f"bad input shape {x.shape}"
        logits = model(x)
        _check_shapes(x, logits)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite eval loss: {loss.item()}")
        batch_loss = loss * len(y)
        batch_correct = (logits.argmax(dim=1) == y).sum()
        loss_sum = batch_loss if loss_sum is None else loss_sum + batch_loss
        correct = batch_correct if correct is None else correct + batch_correct
        num_samples += len(y)
    return _totals(loss_sum, correct, num_samples)
