import base64
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from cifar10 import checkpoint, engine, models
from cifar10.config import Config
from cifar10.contracts import Stats
from cifar10.dashboard.app import create_app

IMAGE = bytes(range(256)) * 12


def _make_run(
    runs: Path, name: str, *, subset: int | None = None, tested: bool = True
) -> None:
    run = runs / name
    run.mkdir(parents=True)
    config = Config(model="linear", epochs=2, subset=subset)
    torch.manual_seed(0)
    model = models.build_model("linear")
    optimizer = engine.build_optimizer(model, config)
    checkpoint.save_checkpoint(
        run / "best.pt",
        model=model,
        optimizer=optimizer,
        scheduler=engine.build_scheduler(optimizer, config, steps_per_epoch=1),
        epoch=1,
        best_val_accuracy=0.5,
        best_epoch=1,
        config=config,
        stats=Stats((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
    )
    (run / "config.json").write_text(json.dumps(asdict(config)))
    lines = [
        {"epoch": 1, "val_accuracy": 0.1, "best_val_accuracy": 0.1},
        {"epoch": 1, "val_accuracy": 0.5, "best_val_accuracy": 0.5},
    ]
    text = "".join(json.dumps(line) + "\n" for line in lines) + '{"epoch": 2, "val'
    (run / "metrics.jsonl").write_text(text)
    if tested:
        (run / "test.json").write_text(json.dumps({"test_accuracy": 0.4}))


@pytest.fixture
def client(tmp_path: Path, fake_cifar_dir: Path) -> TestClient:
    runs = tmp_path / "runs"
    _make_run(runs, "linear")
    _make_run(runs, "untested", tested=False)
    _make_run(runs, "smoke", subset=64)
    app = create_app(str(runs), str(fake_cifar_dir), "cpu", ["testserver"])
    return TestClient(app)


def test_lists_full_runs_only(client: TestClient) -> None:
    listed = client.get("/api/models").json()
    assert [m["name"] for m in listed["models"]] == ["linear", "untested"]
    assert listed["models"][0]["parameters"] == 30730
    assert listed["models"][1]["test_accuracy"] is None
    assert len(listed["classes"]) == 10


def test_metrics_keep_last_line_per_epoch_and_skip_partial(client: TestClient) -> None:
    history = client.get("/api/metrics").json()["linear"]
    assert [(r["epoch"], r["val_accuracy"]) for r in history] == [(1, 0.5)]


def test_predict_returns_distribution(client: TestClient) -> None:
    response = client.post("/api/predict?model=linear", content=IMAGE)
    probabilities = response.json()["probabilities"]
    assert len(probabilities) == 10
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(("size", "status"), [(3071, 422), (3073, 413), (0, 422)])
def test_predict_rejects_wrong_size(client: TestClient, size: int, status: int) -> None:
    response = client.post("/api/predict?model=linear", content=b"\0" * size)
    assert response.status_code == status


@pytest.mark.parametrize("name", ["missing", "smoke", "../linear"])
def test_unknown_model_is_404(client: TestClient, name: str) -> None:
    response = client.post("/api/predict", params={"model": name}, content=IMAGE)
    assert response.status_code == 404


def test_occlusion_shape_and_target(client: TestClient) -> None:
    result = client.post("/api/occlusion?model=linear", content=IMAGE).json()
    probabilities = client.post("/api/predict?model=linear", content=IMAGE).json()
    assert torch.tensor(result["heat"]).shape == (32, 32)
    top = max(range(10), key=probabilities["probabilities"].__getitem__)
    assert result["class_index"] == top


def test_confusion_and_samples_agree(client: TestClient) -> None:
    matrix = client.get("/api/test/confusion?model=linear").json()["matrix"]
    assert [sum(row) for row in matrix] == [4] * 10  # fake test set: 4 per class
    true, pred = next((t, p) for t in range(10) for p in range(10) if matrix[t][p] > 0)
    found = client.get(f"/api/test/samples?model=linear&true={true}&pred={pred}").json()
    assert len(found) == matrix[true][pred]
    assert len(base64.b64decode(found[0]["pixels"])) == 3072


def test_test_set_hidden_until_evaluated(client: TestClient) -> None:
    response = client.get("/api/test/confusion?model=untested")
    assert response.status_code == 409
    assert "evaluate" in response.json()["detail"]


def test_missing_runs_dir(tmp_path: Path) -> None:
    app = create_app(str(tmp_path / "none"), str(tmp_path), "cpu", ["testserver"])
    assert TestClient(app).get("/api/models").json()["models"] == []


def test_foreign_host_rejected(client: TestClient) -> None:
    response = client.get("/api/models", headers={"host": "evil.example"})
    assert response.status_code == 400
