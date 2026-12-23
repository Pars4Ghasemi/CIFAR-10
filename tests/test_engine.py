import math

import pytest
import torch
from torch import nn

from cifar10.engine import evaluate, train_one_epoch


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
