"""CIFAR-10 download, splitting, statistics and batching."""

import hashlib
import os
import pickle
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from cifar10.contracts import DataSplit, Stats

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
_FOLDER = "cifar-10-batches-py"
_TRAIN_FILES = tuple(f"data_batch_{i}" for i in range(1, 6))
_TEST_FILE = "test_batch"


def download_cifar10(data_dir: str) -> Path:
    """Download and extract if needed; return .../cifar-10-batches-py."""
    root = Path(data_dir) / _FOLDER
    if all((root / name).is_file() for name in (*_TRAIN_FILES, _TEST_FILE)):
        return root
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        archive = Path(tmp) / "cifar-10-python.tar.gz"
        with urllib.request.urlopen(CIFAR_URL, timeout=60) as response:
            with archive.open("wb") as file:
                shutil.copyfileobj(response, file)
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "md5").hexdigest()
        if digest != CIFAR_MD5:
            raise RuntimeError(f"MD5 mismatch for {CIFAR_URL}: got {digest}")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        # Move file by file so an interrupted run never looks complete by mistake.
        for name in (*_TRAIN_FILES, _TEST_FILE):
            os.replace(Path(tmp) / _FOLDER / name, root / name)
    return root


def _read_batches(root: Path, names: tuple[str, ...]) -> DataSplit:
    images, labels = [], []
    for name in names:
        with (root / name).open("rb") as file:
            batch = pickle.load(file, encoding="latin1")
        images.append(np.asarray(batch["data"], dtype=np.uint8))
        labels.extend(batch["labels"])
    stacked = np.concatenate(images).reshape(-1, 3, 32, 32)
    return DataSplit(torch.from_numpy(stacked), torch.tensor(labels, dtype=torch.int64))


def load_train_val(
    data_dir: str, val_size: int, seed: int, subset: int | None = None
) -> tuple[DataSplit, DataSplit]:
    """Return the stratified (train, val) split of the training batches."""
    full = _read_batches(download_cifar10(data_dir), _TRAIN_FILES)
    per_class = val_size // 10
    generator = torch.Generator().manual_seed(seed)
    train_parts, val_parts = [], []
    for label in range(10):
        members = torch.nonzero(full.labels == label).flatten()
        if len(members) <= per_class:
            raise ValueError(f"val_size={val_size} leaves no train data for {label}")
        members = members[torch.randperm(len(members), generator=generator)]
        val_parts.append(members[:per_class])
        train_parts.append(members[per_class:])
    train_idx, val_idx = torch.cat(train_parts), torch.cat(val_parts)
    train_idx = train_idx[torch.randperm(len(train_idx), generator=generator)]
    val_idx = val_idx[torch.randperm(len(val_idx), generator=generator)]
    if subset is not None:
        train_idx, val_idx = train_idx[:subset], val_idx[:subset]
    return (
        DataSplit(full.images[train_idx], full.labels[train_idx]),
        DataSplit(full.images[val_idx], full.labels[val_idx]),
    )


def load_test(data_dir: str) -> DataSplit:
    """Return the test set."""
    return _read_batches(download_cifar10(data_dir), (_TEST_FILE,))


def compute_stats(train: DataSplit) -> Stats:
    """Per-channel mean and std of the train split, in [0,1] units."""
    # Histogram of the 256 pixel values: exact, and avoids a float copy of the split.
    levels = torch.arange(256, dtype=torch.float64) / 255
    means, stds = [], []
    for channel in range(3):
        pixels = train.images[:, channel].flatten().long()
        probs = torch.bincount(pixels, minlength=256).double() / pixels.numel()
        mean = (probs * levels).sum()
        means.append(mean.item())
        stds.append((probs * (levels - mean) ** 2).sum().sqrt().item())
    return Stats(mean=tuple(means), std=tuple(stds))


def num_batches(split: DataSplit, batch_size: int, train: bool) -> int:
    """Number of batches iterate_batches yields."""
    raise NotImplementedError


def iterate_batches(
    split: DataSplit,
    stats: Stats,
    batch_size: int,
    device: torch.device,
    *,
    train: bool,
    augment: bool = False,
    cutout: int = 0,
    seed: int = 0,
    epoch: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield normalised (x, y) batches on device."""
    raise NotImplementedError
