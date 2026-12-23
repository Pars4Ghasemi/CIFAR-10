# CIFAR-10 CNN: design

Accuracy and timing figures are estimates until the full run.

## 1. File layout

Owner: F = foundation, A/B/C = workstreams, I = integration.

```
pyproject.toml, uv.lock, .python-version, .gitignore   F
README.md                                              I
src/cifar10/__init__.py                                F
src/cifar10/config.py      Config, CLI parsing         F
src/cifar10/contracts.py   DataSplit, Stats, metrics   F
src/cifar10/runtime.py     device, seeding, env info   F
src/cifar10/data.py                                    A
src/cifar10/models.py                                  B
src/cifar10/engine.py      train/eval epoch, optim     B
src/cifar10/checkpoint.py                              C
src/cifar10/logs.py                                    C
src/cifar10/train.py       fit + CLI                   C
src/cifar10/evaluate.py    final test eval             C
tests/conftest.py, test_config.py, test_runtime.py     F
tests/test_data.py                                     A
tests/test_models.py, test_engine.py                   B
tests/test_checkpoint.py, test_logs.py, test_train.py  C
tests/test_integration.py                              I
```

Dependencies: `torch`, `numpy`; dev: `pytest`, `ruff`. No torchvision (download and
reading are stdlib, augmentation is batched tensor code). No tqdm, tensorboard or yaml.

## 2. Model: ResNet-9 (`resnet9`)

`CBR` = Conv 3x3 (padding 1, no bias), BatchNorm, ReLU.

| Layer | Output (C,H,W) | Params |
|---|---|---|
| input | 3,32,32 | 0 |
| prep: CBR 3->64 | 64,32,32 | 1,856 |
| layer1: CBR 64->128, MaxPool2 | 128,16,16 | 73,984 |
| res1: x + CBR(CBR(x)), 128 | 128,16,16 | 295,424 |
| layer2: CBR 128->256, MaxPool2 | 256,8,8 | 295,424 |
| layer3: CBR 256->512, MaxPool2 | 512,4,4 | 1,180,672 |
| res2: x + CBR(CBR(x)), 512 | 512,4,4 | 4,720,640 |
| MaxPool4, Flatten | 512 | 0 |
| Linear 512->10 (logits) | 10 | 5,130 |
| **Total** | | **6,573,130** |

Baseline (`linear`): Flatten then `Linear(3072, 10)`, 30,730 params, same pipeline with
`--model linear --max-lr 0.01`. Expected val accuracy about 37-41% (assumed).
ResNet-9 expected 92-94% val at 24 epochs (assumed), about 16-18 min on M5 mps.

## 3. Training recipe

- Batch 256, 24 epochs.
- SGD, momentum 0.9, Nesterov, weight decay 5e-4 on params with `ndim > 1` only
  (BN makes conv weights scale-invariant; decaying BN scales and biases only shrinks
  useful offsets).
- `OneCycleLR` stepped per batch: `max_lr=0.2`, `pct_start=0.2`, cosine,
  `total_steps = epochs * steps_per_epoch`, default `cycle_momentum`.
- Training loss: cross-entropy with `label_smoothing=0.1`. Val and test: plain CE.
- Augmentation (train only, on device, after normalisation): pad 4 with zeros and random
  32x32 crop, horizontal flip p=0.5, one 8x8 cutout.
- float32, no AMP.
- `best.pt` chosen by val accuracy. Test runs once, on `best.pt`.

## 4. Interface contracts

Copy these exactly. If one has to change, stop and report to the coordinator.

### config.py and runtime.py (implemented; read the source)

`parse_args(argv) -> (Config, resume)`. Flags are the field names with dashes, plus
`--resume` and `--no-augment`. `select_device`, `seed_everything`, `environment_info`.

### contracts.py (implemented; read the source)

`DataSplit(images uint8 [N,3,32,32] CPU, labels int64 [N] CPU)`,
`Stats(mean, std)` in [0,1] units, `EpochMetrics(loss, accuracy, num_samples)` with
sample-weighted loss and accuracy as a fraction.

### data.py (A)

Signatures are in the stubs.

- Batches are `x` float32 `[B,3,32,32]` normalised and `y` int64 `[B]`, both on `device`.
- `train=True` shuffles and drops the last partial batch. `train=False` keeps order and all
  samples, and never augments.
- Permutation and augmentation parameters come from a CPU `torch.Generator` seeded
  deterministically from `(seed, epoch)`, so resume reproduces the data stream.
- The split is stratified, `val_size // 10` per class, and depends only on `seed`.
- `subset` takes the first `subset` shuffled train indices and the first
  `min(subset, val_size)` val indices.
- `download_cifar10` returns `<data_dir>/cifar-10-batches-py`. It uses `urllib` on
  `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`, checks MD5
  `c58f30108f718f92721af3b95e74349a` before extracting with `filter="data"`, and skips when
  that directory already holds `data_batch_1..5` and `test_batch` (no archive needed).
- Unpickle with `encoding="latin1"`.
- Both load functions call `download_cifar10` themselves.

### models.py and engine.py (B)

- `build_model` raises `ValueError` on an unknown name; output `[B,10]`.
- `train_one_epoch` sets `train()`, asserts `x.shape[1:] == (3,32,32)` and logits `(B,10)`,
  and raises `FloatingPointError` on a non-finite loss or total grad norm
  (`clip_grad_norm_` with `max_norm=inf`) before `optimizer.step()`.
- `evaluate` sets `eval()`, uses `inference_mode`, raises `FloatingPointError` on
  non-finite loss.
- Batches arrive already on the model's device.

### checkpoint.py (C)

```python
{"format_version": 1,
 "epoch": int,                  # last completed, 1-based
 "model": state_dict, "optimizer": state_dict, "scheduler": state_dict,
 "best_val_accuracy": float, "best_epoch": int,
 "config": dict,                # asdict(Config)
 "stats": {"mean": [3 floats], "std": [3 floats]},
 "rng": {"python": random.getstate(),
         "numpy": [str, list[int], int, int, float],
         "torch": ByteTensor,
         "cuda": list[ByteTensor] | None, "mps": ByteTensor | None}}
```

- Write to `<path>.tmp`, then `os.replace`.
- Load with `map_location="cpu"` and `weights_only=True`, so the numpy state is stored as
  plain lists, never an ndarray.
- `load_checkpoint` returns the whole dict.

### train.py and evaluate.py (C)

- `fit` returns `{"best_val_accuracy", "best_epoch", "run_dir"}`.
- Import as modules (`from cifar10 import data, engine, models`) and call
  `engine.train_one_epoch(...)`, so tests can monkeypatch.
- `fit` never calls `load_test`.
- Each epoch: train, validate, save `last.pt` (and `best.pt` if improved), then log.
- Resume loads `last.pt`, restores RNG, starts at `epoch+1`. It raises `ValueError` if any
  config field other than `run_dir`, `data_dir` or `device` differs, so epochs cannot be
  extended on resume.
- A fresh run into a `run_dir` that already has `last.pt` raises.
- `evaluate_test` loads `best.pt`, uses the checkpoint's stats and writes `test.json`.
- CLI: `uv run python -m cifar10.train --run-dir runs/x`, then
  `uv run python -m cifar10.evaluate --run-dir runs/x`.

### logs.py (C)

- `setup_logging`: console and `train.log`, no duplicate handlers.
- `append_metrics`: one JSON line, flushed.
- `run_dir` holds `config.json`, `env.json`, `train.log`, `metrics.jsonl`, `last.pt`,
  `best.pt`, `test.json`.
- A metrics line has `epoch, train_loss, train_accuracy, val_loss, val_accuracy, lr,
  seconds, best_val_accuracy`. Readers take the last line for each epoch.

## 5. Work split

Foundation (on main), then three parallel worktrees, then integration.

Rules for A, B and C: edit only owned files; never touch `pyproject.toml` or `uv.lock`,
no `uv add`; `uv sync --locked` in the worktree; before each commit run the gate, check
`git status` and `git diff`, scan for secrets; Conventional Commits without co-author
trailers; no merging or pushing; tests offline, on CPU, under about 30 s per workstream,
committed with their code.

### A: `data.py`, `tests/test_data.py`
1. `feat(data): download and load CIFAR-10` - checksum mismatch, skip-if-present with a
   mocked download, CHW shapes and dtypes.
2. `feat(data): stratified split and train-only stats` - disjoint, stratified, seeded;
   changing val pixels does not change the stats.
3. `feat(data): batching and augmentation` - shapes, determinism per `(seed, epoch)`,
   different streams across epochs, no augmentation in eval, drop-last counts.

### B: `models.py`, `engine.py`, `tests/test_models.py`, `tests/test_engine.py`
1. `feat(model): add resnet9 and linear baseline` - parameter counts, stage and logit shapes.
2. `feat(engine): train and eval loops with finite checks` - sample-weighted metrics; NaN
   input raises with weights unchanged.
3. `feat(engine): SGD groups and one-cycle schedule` - decay grouping; LR at start, peak, end.
4. `test(engine): overfit one tiny batch` - 8 samples, no augmentation or smoothing, train
   loss below 0.05 on CPU.

### C: `checkpoint.py`, `logs.py`, `train.py`, `evaluate.py` and their three test files
A's and B's functions are stubs in this branch: fake them with monkeypatch.
1. `feat(checkpoint): atomic resumable checkpoints` - round trip with real SGD and OneCycle
   on a tiny module; RNG sequences repeat after restore; loads with `weights_only=True`.
2. `feat(logs): run logging and JSONL metrics`
3. `feat(train): fit loop, resume and CLI` - files written, best selection, config mismatch
   raises, resume starts at the right epoch, `load_test` never called.
4. `feat(eval): final test evaluation`

### Integration
1. `git merge --no-ff` of `feat/data`, `feat/model`, `feat/training`, gate after each.
2. `test: add end-to-end and resume tests` on `fake_cifar_dir` (`val_size=20`, small batch,
   CPU): interrupt after epoch 1 of a 2-epoch run and resume; weights match an
   uninterrupted run. Then `evaluate_test`.
3. Smoke run on mps: `--subset 2048 --epochs 1 --run-dir runs/smoke`, then `evaluate` only to
   check plumbing.
4. `docs: add README`
5. Baseline and full ResNet-9 runs, one test evaluation each, results in the README.
6. Remove worktrees and branches only after asking.

## 6. Risks and open decisions

- Accuracy and end-to-end epoch time are estimates until the full run.
- mps is not bitwise deterministic, so exact resume is tested on CPU only. An interrupted
  epoch restarts from its beginning.
- Contract mistakes surface at integration; fixes go in separate `fix:` commits.
- Hyperparameter changes must be judged on val only.
- The dataset server may be unavailable: report it, do not switch mirrors.
- Pickles are loaded only after the archive passes MD5 (detects corruption, weak against
  tampering).
- CUDA is untested.
- Defaults: ResNet-9 over a VGG-style net, 24 epochs, cutout on, 45k/5k split, no retraining
  on all 50k.
