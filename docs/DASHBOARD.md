# Pixel Inspector (dashboard)

```sh
uv run python -m cifar10.dashboard            # http://127.0.0.1:8000
```

Options: `--runs-dir runs`, `--data-dir data`, `--device auto|cuda|mps|cpu`, `--port 8000`.
Use `--device cpu` while a model is training, so the two do not compete for the GPU.

## What it shows

- **Try it:** draw, drop, upload or webcam. The browser crops and shrinks the image to 32x32.
  "Explain" slides an 8x8 mean-coloured patch (stride 2) over the image and shows how much
  the top class probability drops. It is a rough guide, not proof of what the model uses.
- **Test-set mistakes:** confusion matrix and example images. Only available once a run has
  `test.json` (written by `python -m cifar10.evaluate`), so test results cannot steer a model
  that is still being tuned. Do not choose hyperparameters from this view.
- **Training runs:** curves from each run's `metrics.jsonl`. Reload the page to refresh.

Runs trained with `--subset` (smoke runs) are not listed.

## Limits

- The server listens on 127.0.0.1 only and has no authentication. Do not expose it.
- The model knows 10 classes; any other image still gets one of those labels.
- The first confusion matrix for a model scores all 10,000 test images, then is cached.
- Only point `--runs-dir` and `--data-dir` at files you trust: the dataset files are pickles.

## Static copy (GitHub Pages)

The [live demo](https://pars4ghasemi.github.io/CIFAR-10/) is the same UI with the models exported to
ONNX and run in the browser by ONNX Runtime Web (pinned version and hash in
`src/cifar10/site/__init__.py`). The confusion matrix is precomputed. No CIFAR-10
images are published, so the example-image gallery exists only in the local server. License texts
are copied from `src/cifar10/site/notices/`; refresh them when the runtime version changes. It is a snapshot: rebuild and republish after retraining.

```sh
uv run python -m cifar10.site --runs-dir runs --data-dir data --out site
python3 -m http.server -d site 8766           # preview at http://127.0.0.1:8766
```

The build needs trained runs, the dataset and network access for the runtime (or
`--ort-archive`). `site/` is git-ignored on `main`; its contents are published on the
`gh-pages` branch.
