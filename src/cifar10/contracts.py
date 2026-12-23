"""Types shared between the data, model and training modules."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DataSplit:
    images: torch.Tensor  # uint8 [N,3,32,32], CPU
    labels: torch.Tensor  # int64 [N], CPU


@dataclass(frozen=True)
class Stats:
    mean: tuple[float, float, float]  # in [0,1] units
    std: tuple[float, float, float]


@dataclass(frozen=True)
class EpochMetrics:
    loss: float  # sample-weighted mean
    accuracy: float  # fraction 0..1
    num_samples: int
