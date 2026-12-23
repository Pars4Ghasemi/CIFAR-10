"""Model definitions."""

from torch import nn


def build_model(name: str) -> nn.Module:
    """Build "resnet9" or "linear"; ValueError on unknown name. Output [B,10]."""
    raise NotImplementedError


def count_parameters(model: nn.Module) -> int:
    raise NotImplementedError
