"""Model definitions."""

from collections import OrderedDict

from torch import Tensor, nn


def _cbr(in_channels: int, out_channels: int, *, pool: bool = False) -> nn.Sequential:
    """Conv 3x3 (no bias), BatchNorm, ReLU, optionally followed by MaxPool2."""
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class _Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(_cbr(channels, channels), _cbr(channels, channels))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


def _resnet9() -> nn.Sequential:
    return nn.Sequential(
        OrderedDict(
            prep=_cbr(3, 64),
            layer1=_cbr(64, 128, pool=True),
            res1=_Residual(128),
            layer2=_cbr(128, 256, pool=True),
            layer3=_cbr(256, 512, pool=True),
            res2=_Residual(512),
            pool=nn.MaxPool2d(4),
            flatten=nn.Flatten(),
            fc=nn.Linear(512, 10),
        )
    )


def _linear() -> nn.Sequential:
    return nn.Sequential(
        OrderedDict(flatten=nn.Flatten(), fc=nn.Linear(3 * 32 * 32, 10))
    )


def build_model(name: str) -> nn.Module:
    """Build "resnet9" or "linear"; ValueError on unknown name. Output [B,10]."""
    builders = {"resnet9": _resnet9, "linear": _linear}
    if name not in builders:
        raise ValueError(f"unknown model: {name!r}")
    return builders[name]()


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
