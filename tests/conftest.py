import pickle
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def fake_cifar_dir(tmp_path: Path) -> Path:
    """A data_dir holding tiny synthetic batches in the CIFAR-10 python layout.

    Six files of 40 samples each (4 per class). Pass the returned path as data_dir.
    """
    root = tmp_path / "cifar-10-batches-py"
    root.mkdir()
    rng = np.random.default_rng(0)
    for name in [*(f"data_batch_{i}" for i in range(1, 6)), "test_batch"]:
        batch = {
            "data": rng.integers(0, 256, size=(40, 3072), dtype=np.uint8),
            "labels": [i % 10 for i in range(40)],
        }
        (root / name).write_bytes(pickle.dumps(batch))
    return tmp_path
