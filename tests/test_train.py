"""fit() and evaluate_test() with the data, model and engine layers faked."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from cifar10 import data, engine, evaluate, models, train
from cifar10.checkpoint import save_checkpoint
from cifar10.config import Config
from cifar10.contracts import DataSplit, EpochMetrics, Stats


def _split(size: int) -> DataSplit:
    return DataSplit(
        images=torch.zeros(size, 3, 32, 32, dtype=torch.uint8),
        labels=torch.arange(size) % 10,
    )


@pytest.fixture
def fake(monkeypatch) -> dict:
    """Install fakes; "accuracies" scripts val accuracy, "epochs" records training."""
    state = {"accuracies": [], "epochs": [], "evals": 0, "fail_at": None}

    def iterate_batches(split, stats, batch_size, device, *, train, **kwargs):
        if train:
            state["epochs"].append(kwargs["epoch"])
        for _ in range(2):
            # Global RNG on purpose: resume must restore it.
            x = torch.rand(4, 3, 32, 32) if train else torch.zeros(4, 3, 32, 32)
            yield x, torch.arange(4)

    def train_one_epoch(model, batches, optimizer, scheduler, label_smoothing=0.0):
        for x, y in batches:
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
            scheduler.step()
        return EpochMetrics(1.0, 0.5, 8)

    def evaluate(model, batches):
        state["evals"] += 1
        if state["evals"] == state["fail_at"]:
            raise KeyboardInterrupt
        list(batches)
        return EpochMetrics(2.0, state["accuracies"].pop(0), 8)

    def build_scheduler(optimizer, config, steps_per_epoch):
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.max_lr,
            total_steps=config.epochs * steps_per_epoch,
        )

    def no_test_data(*args, **kwargs):
        raise AssertionError("fit must not load the test set")

    monkeypatch.setattr(data, "load_train_val", lambda *a: (_split(8), _split(8)))
    monkeypatch.setattr(data, "load_test", no_test_data)
    monkeypatch.setattr(
        data, "compute_stats", lambda split: Stats((0.5,) * 3, (0.25,) * 3)
    )
    monkeypatch.setattr(data, "num_batches", lambda *a, **k: 2)
    monkeypatch.setattr(data, "iterate_batches", iterate_batches)
    monkeypatch.setattr(
        models,
        "build_model",
        lambda name: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10)),
    )
    monkeypatch.setattr(
        models, "count_parameters", lambda m: sum(p.numel() for p in m.parameters())
    )
    monkeypatch.setattr(
        engine,
        "build_optimizer",
        lambda m, c: torch.optim.SGD(m.parameters(), lr=c.max_lr, momentum=0.9),
    )
    monkeypatch.setattr(engine, "build_scheduler", build_scheduler)
    monkeypatch.setattr(engine, "train_one_epoch", train_one_epoch)
    monkeypatch.setattr(engine, "evaluate", evaluate)
    return state


def _config(run_dir: Path, **changes) -> Config:
    return replace(
        Config(run_dir=str(run_dir), epochs=3, max_lr=0.01, device="cpu"), **changes
    )


def _metrics(run_dir: Path) -> list[dict]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_writes_run_files_and_selects_best(tmp_path: Path, fake: dict) -> None:
    fake["accuracies"] = [0.3, 0.6, 0.4]
    result = train.fit(_config(tmp_path))
    assert result == {
        "best_val_accuracy": 0.6,
        "best_epoch": 2,
        "run_dir": str(tmp_path),
    }
    for name in ("config.json", "env.json", "train.log", "last.pt", "best.pt"):
        assert (tmp_path / name).exists(), name
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 2
    assert torch.load(tmp_path / "last.pt", weights_only=True)["epoch"] == 3
    records = _metrics(tmp_path)
    assert [r["epoch"] for r in records] == [1, 2, 3]
    assert [r["best_val_accuracy"] for r in records] == [0.3, 0.6, 0.6]
    assert set(records[0]) == {
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "lr",
        "seconds",
        "best_val_accuracy",
    }


def test_resume_matches_uninterrupted_run(tmp_path: Path, fake: dict) -> None:
    fake["accuracies"] = [0.3, 0.6, 0.4]
    train.fit(_config(tmp_path / "full"))

    fake.update(accuracies=[0.3, 0.6, 0.4], epochs=[], evals=0, fail_at=2)
    with pytest.raises(KeyboardInterrupt):
        train.fit(_config(tmp_path / "cut"))
    fake.update(accuracies=[0.6, 0.4], epochs=[], fail_at=None)
    result = train.fit(_config(tmp_path / "cut"), resume=True)

    assert fake["epochs"] == [2, 3]
    assert result["best_epoch"] == 2
    full = torch.load(tmp_path / "full" / "last.pt", weights_only=True)["model"]
    cut = torch.load(tmp_path / "cut" / "last.pt", weights_only=True)["model"]
    for key in full:
        torch.testing.assert_close(full[key], cut[key], rtol=0, atol=0)


def test_resume_rejects_changed_config(tmp_path: Path, fake: dict) -> None:
    fake["accuracies"] = [0.3, 0.6, 0.4]
    train.fit(_config(tmp_path))
    with pytest.raises(ValueError, match="epochs"):
        train.fit(_config(tmp_path, epochs=5), resume=True)
    train.fit(_config(tmp_path, data_dir="elsewhere"), resume=True)


def test_fresh_run_refuses_existing_checkpoint(tmp_path: Path, fake: dict) -> None:
    fake["accuracies"] = [0.3, 0.6, 0.4]
    train.fit(_config(tmp_path))
    with pytest.raises(FileExistsError):
        train.fit(_config(tmp_path))


EVAL_STATS = Stats(mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6))


def test_evaluates_best_checkpoint_and_writes_json(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    saved = nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    optimizer = torch.optim.SGD(saved.parameters(), lr=0.1)
    save_checkpoint(
        tmp_path / "best.pt",
        model=saved,
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.1, total_steps=2
        ),
        epoch=4,
        best_val_accuracy=0.7,
        best_epoch=4,
        config=Config(data_dir="saved-data", batch_size=16),
        stats=EVAL_STATS,
    )
    seen = {}
    split = DataSplit(torch.zeros(1), torch.zeros(1))

    def load_test(data_dir: str) -> DataSplit:
        seen["data_dir"] = data_dir
        return split

    def iterate_batches(split, stats, batch_size, device, *, train):
        seen.update(stats=stats, batch_size=batch_size, train=train)
        return iter([])

    def fake_evaluate(model, batches) -> EpochMetrics:
        torch.testing.assert_close(model[1].weight, saved[1].weight)
        return EpochMetrics(loss=1.5, accuracy=0.65, num_samples=20)

    monkeypatch.setattr(
        models,
        "build_model",
        lambda name: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10)),
    )
    monkeypatch.setattr(data, "load_test", load_test)
    monkeypatch.setattr(data, "iterate_batches", iterate_batches)
    monkeypatch.setattr(engine, "evaluate", fake_evaluate)

    evaluate.main(["--run-dir", str(tmp_path), "--device", "cpu"])

    assert seen == {
        "data_dir": "saved-data",
        "stats": EVAL_STATS,
        "batch_size": 16,
        "train": False,
    }
    assert json.loads((tmp_path / "test.json").read_text()) == {
        "test_loss": 1.5,
        "test_accuracy": 0.65,
        "num_samples": 20,
        "epoch": 4,
        "best_val_accuracy": 0.7,
    }
    assert "test_accuracy=0.6500" in capsys.readouterr().out
