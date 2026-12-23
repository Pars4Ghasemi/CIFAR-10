"""CIFAR-10 download, splitting, statistics and batching."""

from collections.abc import Iterator
from pathlib import Path

import torch

from cifar10.contracts import DataSplit, Stats


def download_cifar10(data_dir: str) -> Path:
    """Download and extract if needed; return .../cifar-10-batches-py."""
    raise NotImplementedError


def load_train_val(
    data_dir: str, val_size: int, seed: int, subset: int | None = None
) -> tuple[DataSplit, DataSplit]:
    """Return the stratified (train, val) split of the training batches."""
    raise NotImplementedError


def load_test(data_dir: str) -> DataSplit:
    """Return the test set."""
    raise NotImplementedError


def compute_stats(train: DataSplit) -> Stats:
    """Per-channel mean and std of the train split, in [0,1] units."""
    raise NotImplementedError


def num_batches(split: DataSplit, batch_size: int, train: bool) -> int:
    """Number of batches iterate_batches yields."""
    raise NotImplementedError


def iterate_batches(
    split: DataSplit,
    stats: Stats,
    batch_size: int,
    device: torch.device,
    *,
    train: bool,
    augment: bool = False,
    cutout: int = 0,
    seed: int = 0,
    epoch: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield normalised (x, y) batches on device."""
    raise NotImplementedError
