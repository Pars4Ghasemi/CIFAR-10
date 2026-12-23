import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from cifar10.checkpoint import load_checkpoint, save_checkpoint
from cifar10.config import Config
from cifar10.contracts import Stats

STATS = Stats(mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6))


def _make():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.2, total_steps=10
    )
    return model, optimizer, scheduler


def _step(model, optimizer, scheduler) -> None:
    optimizer.zero_grad()
    model(torch.ones(3, 4)).sum().backward()
    optimizer.step()
    scheduler.step()


def _draw() -> tuple:
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def _save(path: Path, model, optimizer, scheduler) -> None:
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=3,
        best_val_accuracy=0.5,
        best_epoch=2,
        config=Config(),
        stats=STATS,
    )


def test_round_trip_restores_training_state(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    model, optimizer, scheduler = _make()
    _step(model, optimizer, scheduler)
    _save(path, model, optimizer, scheduler)
    expected_draw = _draw()
    _step(model, optimizer, scheduler)

    other, other_opt, other_sched = _make()
    checkpoint = load_checkpoint(
        path,
        model=other,
        optimizer=other_opt,
        scheduler=other_sched,
        restore_rng=True,
    )
    assert _draw() == expected_draw
    _step(other, other_opt, other_sched)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert other_sched.get_last_lr() == scheduler.get_last_lr()
    assert checkpoint["epoch"] == 3
    assert checkpoint["best_epoch"] == 2
    assert checkpoint["config"]["model"] == "resnet9"
    assert checkpoint["stats"] == {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]}


def test_loads_with_weights_only_and_leaves_no_tmp(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    _save(path, *_make())
    assert torch.load(path, weights_only=True)["format_version"] == 1
    assert list(tmp_path.iterdir()) == [path]


def test_failed_write_keeps_previous_file(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "last.pt"
    _save(path, *_make())
    before = path.read_bytes()

    def fail(obj, target) -> None:
        Path(target).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        _save(path, *_make())
    assert path.read_bytes() == before
