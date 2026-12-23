"""Read trained runs and answer questions about them. No web code here."""

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from cifar10 import checkpoint, data, models, runtime
from cifar10.contracts import DataSplit, Stats

CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
IMAGE_BYTES = 3 * 32 * 32
_PATCH, _STRIDE = 8, 2
_EVAL_BATCH = 256


class UnknownRun(LookupError):
    """No servable run with that name."""


class Unavailable(RuntimeError):
    """The run exists but the requested view cannot be built yet."""


@dataclass
class _Loaded:
    mtime_ns: int
    model: nn.Module
    mean: torch.Tensor  # [1,3,1,1] on the device
    std: torch.Tensor
    predictions: tuple[torch.Tensor, torch.Tensor] | None = None  # pred, confidence


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class Inspector:
    """Serves every full (non-subset) run found under runs_dir."""

    def __init__(self, runs_dir: str, data_dir: str, device: str = "auto") -> None:
        self.runs_dir = Path(runs_dir)
        self.data_dir = data_dir
        self.device = runtime.select_device(device)
        self._loaded: dict[str, _Loaded] = {}
        self._test: DataSplit | None = None
        # One model call at a time: predictable memory use on a small local server.
        self._lock = threading.Lock()

    def _runs(self) -> dict[str, dict]:
        """name -> config, skipping smoke runs trained on a subset."""
        if not self.runs_dir.is_dir():
            return {}
        runs = {}
        for path in sorted(self.runs_dir.iterdir()):
            config = _read_json(path / "config.json")
            if config and config.get("subset") is None:
                runs[path.name] = config
        return runs

    def list_models(self) -> list[dict]:
        listed = []
        for name, config in self._runs().items():
            run = self.runs_dir / name
            if not (run / "best.pt").is_file():
                continue
            records = self._history(run)
            test = _read_json(run / "test.json")
            listed.append(
                {
                    "name": name,
                    "model": config["model"],
                    "parameters": models.count_parameters(
                        models.build_model(config["model"])
                    ),
                    "epochs_done": records[-1]["epoch"] if records else 0,
                    "epochs_total": config["epochs"],
                    "val_accuracy": records[-1]["best_val_accuracy"]
                    if records
                    else None,
                    "test_accuracy": test["test_accuracy"] if test else None,
                }
            )
        return listed

    def _history(self, run: Path) -> list[dict]:
        """One record per epoch (the last line wins), sorted by epoch."""
        by_epoch = {}
        try:
            lines = (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written by a live run
            by_epoch[record["epoch"]] = record
        return [by_epoch[epoch] for epoch in sorted(by_epoch)]

    def metrics(self) -> dict[str, list[dict]]:
        return {name: self._history(self.runs_dir / name) for name in self._runs()}

    def _load(self, name: str) -> _Loaded:
        """Return the cached model for a run, reloading if best.pt changed."""
        # Only names found by scanning runs_dir are accepted: no path traversal.
        if name not in self._runs():
            raise UnknownRun(name)
        path = self.runs_dir / name / "best.pt"
        if not path.is_file():
            raise UnknownRun(name)
        mtime_ns = path.stat().st_mtime_ns
        cached = self._loaded.get(name)
        if cached and cached.mtime_ns == mtime_ns:
            return cached
        saved = checkpoint.read_checkpoint(path)
        model = models.build_model(saved["config"]["model"])
        model.load_state_dict(saved["model"])
        model.to(self.device).eval()
        stats = Stats(tuple(saved["stats"]["mean"]), tuple(saved["stats"]["std"]))
        mean = torch.tensor(stats.mean, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(stats.std, device=self.device).view(1, 3, 1, 1)
        self._loaded[name] = _Loaded(mtime_ns, model, mean, std)
        return self._loaded[name]

    def _probabilities(self, loaded: _Loaded, images: torch.Tensor) -> torch.Tensor:
        """images: uint8 [N,3,32,32] on CPU -> probabilities [N,10] on CPU."""
        x = (images.to(self.device).float() / 255 - loaded.mean) / loaded.std
        with torch.inference_mode():
            probs = loaded.model(x).softmax(dim=1).cpu()
        if not torch.isfinite(probs).all():
            raise Unavailable("the model produced non-finite outputs")
        return probs

    @staticmethod
    def _decode(pixels: bytes) -> torch.Tensor:
        """3072 interleaved RGB bytes (row major) -> uint8 [1,3,32,32]."""
        if len(pixels) != IMAGE_BYTES:
            raise ValueError(f"expected {IMAGE_BYTES} bytes, got {len(pixels)}")
        flat = torch.frombuffer(bytearray(pixels), dtype=torch.uint8)
        return flat.view(32, 32, 3).permute(2, 0, 1).unsqueeze(0).contiguous()

    def predict(self, name: str, pixels: bytes) -> list[float]:
        image = self._decode(pixels)
        with self._lock:
            return self._probabilities(self._load(name), image)[0].tolist()

    def occlusion(self, name: str, pixels: bytes) -> dict:
        """How much the top class loses when each region is greyed out.

        An 8x8 patch of the train mean slides with stride 2. A pixel's value is the
        mean probability drop over all patches that cover it.
        """
        image = self._decode(pixels)
        offsets = range(0, 32 - _PATCH + 1, _STRIDE)
        boxes = [(top, left) for top in offsets for left in offsets]
        with self._lock:
            loaded = self._load(name)
            fill = (loaded.mean.cpu() * 255).round().to(torch.uint8)[0]
            batch = image.repeat(len(boxes) + 1, 1, 1, 1)  # row 0 stays intact
            for row, (top, left) in enumerate(boxes, start=1):
                batch[row, :, top : top + _PATCH, left : left + _PATCH] = fill
            probs = self._probabilities(loaded, batch)
        target = int(probs[0].argmax())
        total, count = torch.zeros(32, 32), torch.zeros(32, 32)
        for (top, left), drop in zip(
            boxes, probs[0, target] - probs[1:, target], strict=True
        ):
            total[top : top + _PATCH, left : left + _PATCH] += drop
            count[top : top + _PATCH, left : left + _PATCH] += 1
        heat = total / count.clamp(min=1)
        return {
            "class_index": target,
            "probability": float(probs[0, target]),
            "heat": heat.tolist(),
        }

    def _test_predictions(
        self, name: str
    ) -> tuple[DataSplit, torch.Tensor, torch.Tensor]:
        with self._lock:
            loaded = self._load(name)
            # Test results stay hidden until the run's one official evaluation exists,
            # so browsing them cannot steer a model that is still being tuned.
            if not (self.runs_dir / name / "test.json").is_file():
                raise Unavailable(
                    "This run has no test evaluation yet. Finish training, then run "
                    f"python -m cifar10.evaluate --run-dir {self.runs_dir / name}"
                )
            if self._test is None:
                # load_test downloads when any batch is missing; never do that here.
                folder = Path(self.data_dir) / "cifar-10-batches-py"
                names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
                if not all((folder / batch).is_file() for batch in names):
                    raise Unavailable(f"CIFAR-10 not found in {self.data_dir}")
                self._test = data.load_test(self.data_dir)
            if loaded.predictions is None:
                probs = torch.cat(
                    [
                        self._probabilities(loaded, chunk)
                        for chunk in self._test.images.split(_EVAL_BATCH)
                    ]
                )
                confidence, predicted = probs.max(dim=1)
                loaded.predictions = (predicted, confidence)
            return self._test, *loaded.predictions

    def confusion(self, name: str) -> dict:
        """matrix[true][predicted] counts over the test set."""
        split, predicted, _ = self._test_predictions(name)
        cells = split.labels * 10 + predicted
        matrix = torch.bincount(cells, minlength=100).view(10, 10)
        return {
            "matrix": matrix.tolist(),
            "accuracy": float((predicted == split.labels).float().mean()),
            "num_samples": len(split.labels),
        }

    def samples(self, name: str, true: int, pred: int, limit: int) -> list[dict]:
        """Test images of one confusion cell, most confident first."""
        split, predicted, confidence = self._test_predictions(name)
        match = torch.nonzero((split.labels == true) & (predicted == pred)).flatten()
        match = match[confidence[match].argsort(descending=True)][:limit]
        return [
            {
                "index": int(i),
                "confidence": float(confidence[i]),
                "pixels": split.images[i].permute(1, 2, 0).numpy().tobytes(),
            }
            for i in match
        ]
