# CIFAR-10 CNN

ResNet-9 image classifier with a linear baseline, in plain PyTorch (no torchvision).
The design and interface contracts are in `docs/DESIGN.md`; read it before changing a signature,
the checkpoint schema or the log format.

## Commands

```sh
uv sync --locked
uv run ruff check --fix . && uv run ruff format . && uv run pytest -q   # gate
uv run python -m cifar10.train --subset 2048 --epochs 1 --run-dir runs/smoke
uv run python -m cifar10.train --run-dir runs/resnet9
uv run python -m cifar10.train --model linear --max-lr 0.01 --run-dir runs/linear
uv run python -m cifar10.evaluate --run-dir runs/resnet9                # test set, once
uv run python -m cifar10.dashboard                                      # http://127.0.0.1:8000
```

## Layout (`src/cifar10/`)

| Module | Role |
|---|---|
| `config.py`, `contracts.py`, `runtime.py` | config/CLI, shared types, device and seeding |
| `data.py` | download, stratified split, augmentation, batching |
| `models.py`, `engine.py` | ResNet-9 and baseline, train/eval epoch, optimizer |
| `checkpoint.py`, `logs.py` | resumable checkpoints, run logging |
| `train.py`, `evaluate.py` | fit loop and final test evaluation |
| `dashboard/` | FastAPI model inspector, see `docs/DASHBOARD.md` |

## Rules

- Tune on validation only. `fit` never calls `load_test`; test runs once per model on `best.pt`.
- Normalisation stats come from the train split only.
- Tests are offline and run on CPU (`fake_cifar_dir` in `tests/conftest.py`).
- `data/`, `runs/` and `*.pt` stay out of git.

## Parallel work

Workstreams own disjoint files and do not edit `pyproject.toml` or `uv.lock`:
data (`data.py`), model (`models.py`, `engine.py`), training (`checkpoint.py`, `logs.py`,
`train.py`, `evaluate.py`), each with its matching tests.
