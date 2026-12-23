"""End-to-end runs through the real data, model and engine modules."""

import json
from pathlib import Path

import pytest
import torch

from cifar10 import checkpoint, engine
from cifar10.config import Config
from cifar10.evaluate import evaluate_test
from cifar10.train import fit


def _config(data_dir: Path, run_dir: Path) -> Config:
    return Config(
        run_dir=str(run_dir),
        data_dir=str(data_dir),
        epochs=2,
        batch_size=16,
        max_lr=0.05,
        val_size=20,
        subset=64,
        device="cpu",
    )


def test_resumed_run_matches_uninterrupted_run(
    fake_cifar_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = _config(fake_cifar_dir, tmp_path / "full")
    fit(full)

    split = _config(fake_cifar_dir, tmp_path / "split")
    real_train = engine.train_one_epoch
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_train(*args, **kwargs)

    monkeypatch.setattr(engine, "train_one_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit(split)
    monkeypatch.setattr(engine, "train_one_epoch", real_train)
    fit(split, resume=True)

    weights = [
        checkpoint.read_checkpoint(Path(c.run_dir) / "last.pt")["model"]
        for c in (full, split)
    ]
    assert weights[0].keys() == weights[1].keys()
    for name, value in weights[0].items():
        torch.testing.assert_close(value, weights[1][name], rtol=0, atol=0)

    metrics = evaluate_test(split.run_dir, device="cpu")
    assert metrics.num_samples == 40
    saved = json.loads((Path(split.run_dir) / "test.json").read_text())
    assert saved["test_accuracy"] == metrics.accuracy
