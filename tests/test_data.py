import io
import tarfile
from pathlib import Path

import pytest
import torch

from cifar10 import data


def _no_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("network access attempted")


def _fake_archive(data_dir: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(data_dir / "cifar-10-batches-py", arcname="cifar-10-batches-py")
    return buffer.getvalue()


def test_download_skips_when_present(
    fake_cifar_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data.urllib.request, "urlopen", _no_network)
    root = data.download_cifar10(str(fake_cifar_dir))
    assert root == fake_cifar_dir / "cifar-10-batches-py"


def test_download_extracts_verified_archive(
    fake_cifar_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _fake_archive(fake_cifar_dir)
    monkeypatch.setattr(data, "CIFAR_MD5", data.hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload)
    )
    target = tmp_path / "fresh"
    root = data.download_cifar10(str(target))
    assert sorted(p.name for p in root.iterdir()) == [
        *(f"data_batch_{i}" for i in range(1, 6)),
        "test_batch",
    ]
    assert [p.name for p in target.iterdir()] == ["cifar-10-batches-py"]


def test_download_rejects_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"corrupt")
    )
    with pytest.raises(RuntimeError, match="MD5"):
        data.download_cifar10(str(tmp_path))
    assert not list((tmp_path / "cifar-10-batches-py").iterdir())


def test_load_test_shapes_and_dtypes(fake_cifar_dir: Path) -> None:
    split = data.load_test(str(fake_cifar_dir))
    assert split.images.shape == (40, 3, 32, 32)
    assert split.images.dtype == torch.uint8
    assert split.labels.shape == (40,)
    assert split.labels.dtype == torch.int64


def test_split_is_disjoint_stratified_and_seeded(fake_cifar_dir: Path) -> None:
    train, val = data.load_train_val(str(fake_cifar_dir), val_size=50, seed=1)
    assert len(train.labels) == 150
    assert torch.bincount(val.labels).tolist() == [5] * 10
    assert torch.bincount(train.labels).tolist() == [15] * 10
    rows = torch.cat([train.images, val.images]).flatten(1)
    assert len(torch.unique(rows, dim=0)) == 200

    again, _ = data.load_train_val(str(fake_cifar_dir), val_size=50, seed=1)
    other, _ = data.load_train_val(str(fake_cifar_dir), val_size=50, seed=2)
    assert torch.equal(train.images, again.images)
    assert not torch.equal(train.images, other.images)


def test_subset_takes_prefix(fake_cifar_dir: Path) -> None:
    full, full_val = data.load_train_val(str(fake_cifar_dir), val_size=20, seed=0)
    small, small_val = data.load_train_val(
        str(fake_cifar_dir), val_size=20, seed=0, subset=32
    )
    assert torch.equal(small.images, full.images[:32])
    assert torch.equal(small_val.images, full_val.images)


def test_stats_match_direct_computation() -> None:
    images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8)
    stats = data.compute_stats(data.DataSplit(images, torch.zeros(20).long()))
    scaled = images.double() / 255
    assert stats.mean == pytest.approx(scaled.mean((0, 2, 3)).tolist())
    assert stats.std == pytest.approx(scaled.std((0, 2, 3), correction=0).tolist())


def test_stats_ignore_val_pixels(fake_cifar_dir: Path) -> None:
    train, val = data.load_train_val(str(fake_cifar_dir), val_size=50, seed=0)
    before = data.compute_stats(train)
    val.images.zero_()
    assert data.compute_stats(train) == before
