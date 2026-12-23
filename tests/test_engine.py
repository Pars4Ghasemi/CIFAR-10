import math

import pytest
import torch
from torch import nn

from cifar10.config import Config
from cifar10.engine import (
    build_optimizer,
    build_scheduler,
    evaluate,
    train_one_epoch,
)
from cifar10.models import build_model


def _tiny_model() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))


def _batches(sizes: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(0)
    return [
        (
            torch.randn(n, 3, 32, 32, generator=generator),
            torch.randint(0, 10, (n,), generator=generator),
        )
        for n in sizes
    ]


def test_evaluate_metrics_are_sample_weighted() -> None:
    model = _tiny_model()
    batches = _batches([6, 2])
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([b[1] for b in batches])
    with torch.no_grad():
        logits = model(x)
    metrics = evaluate(model, batches)
    assert metrics.num_samples == 8
    assert math.isclose(
        metrics.loss, nn.functional.cross_entropy(logits, y).item(), rel_tol=1e-5
    )
    assert metrics.accuracy == (logits.argmax(1) == y).float().mean().item()
    assert not model.training


def test_train_one_epoch_updates_weights() -> None:
    model = _tiny_model()
    before = model[1].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    metrics = train_one_epoch(model, _batches([4, 4]), optimizer, None)
    assert metrics.num_samples == 8
    assert model.training
    assert not torch.equal(model[1].weight, before)


def test_nan_input_raises_without_updating() -> None:
    model = _tiny_model()
    before = model[1].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = _batches([4])[0]
    x[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        train_one_epoch(model, [(x, y)], optimizer, None)
    assert torch.equal(model[1].weight, before)
    with pytest.raises(FloatingPointError):
        evaluate(model, [(x, y)])


def test_non_finite_gradient_raises_without_updating() -> None:
    model = _tiny_model()
    before = model[1].weight.detach().clone()
    model[1].weight.register_hook(lambda grad: grad * float("inf"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(FloatingPointError, match="gradient"):
        train_one_epoch(model, _batches([4]), optimizer, None)
    assert torch.equal(model[1].weight, before)


def test_optimizer_decays_only_weights_with_ndim_above_one() -> None:
    model = build_model("resnet9")
    optimizer = build_optimizer(model, Config())
    decay, no_decay = optimizer.param_groups
    assert decay["weight_decay"] == 5e-4
    assert no_decay["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decay["params"])
    assert all(p.ndim <= 1 for p in no_decay["params"])
    total = len(decay["params"]) + len(no_decay["params"])
    assert total == len(list(model.parameters()))
    assert optimizer.defaults["nesterov"]


def test_one_cycle_lr_start_peak_end() -> None:
    config = Config(epochs=10, max_lr=0.2, pct_start=0.2)
    optimizer = build_optimizer(_tiny_model(), config)
    scheduler = build_scheduler(optimizer, config, steps_per_epoch=10)
    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert math.isclose(lrs[0], 0.2 / 25)
    assert math.isclose(max(lrs), 0.2)
    assert lrs.index(max(lrs)) == 19
    assert math.isclose(lrs[-1], 0.2 / 25 / 1e4)


def test_resnet9_overfits_one_tiny_batch() -> None:
    torch.manual_seed(0)
    model = build_model("resnet9")
    optimizer = build_optimizer(model, Config(max_lr=0.02))
    batch = (torch.randn(8, 3, 32, 32), torch.arange(8))
    for _ in range(300):
        metrics = train_one_epoch(model, [batch], optimizer, None)
        if metrics.loss < 0.05:
            break
    assert metrics.loss < 0.05
