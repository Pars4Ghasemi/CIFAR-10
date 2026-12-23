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


CPU = torch.device("cpu")
UNIT = data.Stats(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))


def _split(n: int = 20) -> data.DataSplit:
    images = torch.randint(1, 256, (n, 3, 32, 32), dtype=torch.uint8)
    return data.DataSplit(images, torch.arange(n))


def _collect(split: data.DataSplit, **kwargs: object) -> list:
    return list(data.iterate_batches(split, UNIT, 8, CPU, **kwargs))


def test_batch_shapes_counts_and_drop_last() -> None:
    split = _split()
    train, evaluation = _collect(split, train=True), _collect(split, train=False)
    assert data.num_batches(split, 8, train=True) == len(train) == 2
    assert data.num_batches(split, 8, train=False) == len(evaluation) == 3
    x, y = train[0]
    assert x.shape == (8, 3, 32, 32) and x.dtype == torch.float32
    assert y.shape == (8,) and y.dtype == torch.int64
    assert len(evaluation[-1][1]) == 4


def test_eval_keeps_order_and_never_augments() -> None:
    split = _split()
    batches = _collect(split, train=False, augment=True, cutout=8)
    assert torch.equal(torch.cat([y for _, y in batches]), split.labels)
    assert torch.allclose(torch.cat([x for x, _ in batches]), split.images / 255)


def test_stream_is_determined_by_seed_and_epoch() -> None:
    split = _split()
    kwargs = {"train": True, "augment": True, "cutout": 8, "seed": 3}
    first = _collect(split, epoch=1, **kwargs)
    torch.manual_seed(123)  # global RNG must not matter
    second = _collect(split, epoch=1, **kwargs)
    other = _collect(split, epoch=2, **kwargs)
    for (x1, y1), (x2, y2) in zip(first, second, strict=True):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(first[0][1], other[0][1])
    assert not torch.equal(first[0][0], other[0][0])


def test_augment_is_a_crop_or_its_mirror() -> None:
    split = _split(8)
    x, y = _collect(split, train=True, augment=True, cutout=0)[0]
    padded = torch.nn.functional.pad(split.images / 255, (4, 4, 4, 4))
    for image, label in zip(x, y, strict=True):
        crops = padded[label].unfold(1, 32, 1).unfold(2, 32, 1)  # [3,9,9,32,32]
        crops = crops.permute(1, 2, 0, 3, 4).reshape(81, 3, 32, 32)
        candidates = torch.cat([crops, crops.flip(3)])
        assert (candidates - image).abs().amax((1, 2, 3)).min() < 1e-6


def test_cutout_zeroes_one_square() -> None:
    x = torch.ones(16, 3, 32, 32)
    plain = data._augment(x, 0, torch.Generator().manual_seed(0))
    out = data._augment(x, 8, torch.Generator().manual_seed(0))
    # Same generator seed: identical crop and flip, so any difference is the hole.
    holes = (out != plain).any(1)  # [B,32,32]
    for hole, image in zip(holes, out, strict=True):
        rows, cols = torch.nonzero(hole, as_tuple=True)
        assert 0 < len(rows) <= 64
        assert rows.max() - rows.min() < 8 and cols.max() - cols.min() < 8
        assert (image[:, hole] == 0).all()
