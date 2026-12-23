# cifar10

ResNet-9 (6.57M parameters) for CIFAR-10 in plain PyTorch, with a linear softmax baseline.
Design and interfaces: [docs/DESIGN.md](docs/DESIGN.md).

**[Live demo](https://pars4ghasemi.github.io/CIFAR-10/)**: classify your own drawings and images and browse
the model's mistakes. It runs entirely in your browser; nothing is uploaded.

## Setup

```sh
uv sync --locked
```

## Train and evaluate

```sh
uv run python -m cifar10.train --subset 2048 --epochs 1 --run-dir runs/smoke   # plumbing check
uv run python -m cifar10.train --run-dir runs/resnet9
uv run python -m cifar10.train --model linear --max-lr 0.01 --run-dir runs/linear
uv run python -m cifar10.evaluate --run-dir runs/resnet9
```

The dataset (about 170 MB) is downloaded to `data/` on first use and checked against its MD5.
The device is picked as cuda, then mps, then cpu (`--device` overrides it).
Add `--resume` with the same flags to continue an interrupted run from `last.pt`.

The smoke run only checks plumbing: with 8 steps the one-cycle warmup lasts about one step,
so its loss diverges.

Each run directory holds `config.json`, `env.json`, `train.log`, `metrics.jsonl`,
`last.pt`, `best.pt` and, after evaluation, `test.json`.

## Data protocol

- 45,000 train / 5,000 validation, stratified, seed 42. Normalisation stats come from train only.
- `best.pt` is selected by validation accuracy. The 10,000 test images are used once per model.

## Tests

```sh
uv run ruff check --fix . && uv run ruff format . && uv run pytest -q
```

Tests are offline and run on CPU.

## Results

One run each, seed 42, torch 2.16.0 on an Apple M5 (mps). `best.pt` chosen on validation.

| Model | Best epoch | Val accuracy | Test accuracy | Test loss |
|---|---|---|---|---|
| Linear baseline | 23 | 40.22% | 38.86% | 1.767 |
| ResNet-9 | 24 | 92.84% | 91.92% | 0.313 |

ResNet-9 takes about 39 s per epoch.

## Dashboard

See [docs/DASHBOARD.md](docs/DASHBOARD.md).

## Citation

Models are trained and evaluated on [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html),
created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton:

> Alex Krizhevsky. [Learning Multiple Layers of Features from Tiny
> Images](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf). Technical report,
> University of Toronto, 2009.

```bibtex
@techreport{krizhevsky2009learning,
  author      = {Alex Krizhevsky},
  title       = {Learning Multiple Layers of Features from Tiny Images},
  institution = {University of Toronto},
  year        = {2009}
}
```

## License

The code is MIT licensed, see [LICENSE](LICENSE). The CIFAR-10 images are not covered by it.
Third-party licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
