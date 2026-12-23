import random

import numpy as np
import pytest
import torch

from cifar10.runtime import environment_info, seed_everything, select_device


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_preference_order(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert select_device().type == expected


def test_bad_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        select_device("cuda")
    with pytest.raises(ValueError):
        select_device("tpu")


def test_seeding_is_reproducible() -> None:
    def draw() -> tuple[float, float, float]:
        seed_everything(7)
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    assert draw() == draw()


def test_environment_info() -> None:
    info = environment_info(torch.device("cpu"))
    assert set(info) == {"python", "torch", "numpy", "platform", "device", "git_sha"}
    assert info["device"] == "cpu"
