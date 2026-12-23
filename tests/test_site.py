import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from test_dashboard import _make_run

from cifar10 import checkpoint, models, site


def _fake_runtime(out: Path) -> None:
    (out / "ort.wasm.min.mjs").write_text("")


def test_build_writes_relative_self_contained_site(
    tmp_path: Path, fake_cifar_dir: Path
) -> None:
    runs, out = tmp_path / "runs", tmp_path / "site"
    _make_run(runs, "linear")
    _make_run(runs, "untested", tested=False)
    site.build(str(runs), str(fake_cifar_dir), out, runtime=_fake_runtime)

    page = (out / "index.html").read_text()
    assert "never uploaded" in page and "Content-Security-Policy" in page
    assert 'href="/' not in page and 'src="/' not in page
    assert (out / ".nojekyll").is_file()
    assert "/api/" not in (out / "static" / "backend.js").read_text()
    info = json.loads((out / "data" / "site.json").read_text())
    assert [m["name"] for m in info["models"]] == ["linear", "untested"]
    assert info["models"][0]["mean"] == [0.5, 0.5, 0.5]
    matrix = json.loads((out / "data" / "confusion-linear.json").read_text())["matrix"]
    assert len(matrix) == 10
    assert not list((out / "data").glob("samples-*"))
    assert all(b"pixels" not in p.read_bytes() for p in (out / "data").iterdir())
    assert "export const samples = null" in (out / "static" / "backend.js").read_text()
    assert "Learning\n    Multiple Layers of Features from Tiny Images" in page
    for target in ("LICENSE.txt", "vendor/LICENSE.txt"):
        assert "Permission is hereby granted" in (out / target).read_text()
    assert (out / "vendor" / "ThirdPartyNotices.txt").stat().st_size > 100_000
    hidden = json.loads((out / "data" / "confusion-untested.json").read_text())
    assert hidden == {"unavailable": True}
    for path in out.rglob("*"):
        if path.is_file():
            assert str(tmp_path).encode() not in path.read_bytes(), path

    site.build(str(runs), str(fake_cifar_dir), out, runtime=_fake_runtime)  # rebuild


def test_onnx_matches_pytorch_without_local_paths(tmp_path: Path) -> None:
    _make_run(tmp_path, "linear")
    out = tmp_path / "linear.onnx"
    site.export_onnx(tmp_path / "linear" / "best.pt", out)
    model = models.build_model("linear")
    saved = checkpoint.read_checkpoint(tmp_path / "linear" / "best.pt")
    model.load_state_dict(saved["model"])
    x = torch.randn(3, 3, 32, 32)
    (logits,) = ReferenceEvaluator(onnx.load(out)).run(None, {"x": x.numpy()})
    torch.testing.assert_close(torch.from_numpy(logits), model.eval()(x))
    assert b"site-packages" not in out.read_bytes()
    assert str(Path.home()).encode() not in out.read_bytes()


def test_build_refuses_foreign_directory(tmp_path: Path, fake_cifar_dir: Path) -> None:
    _make_run(tmp_path / "runs", "linear")
    out = tmp_path / "keep"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="not empty"):
        site.build(
            str(tmp_path / "runs"), str(fake_cifar_dir), out, runtime=_fake_runtime
        )
    assert (out / "notes.txt").read_text() == "mine"


def test_runtime_hash_is_checked(tmp_path: Path) -> None:
    archive = tmp_path / "ort.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in site.ORT_FILES:
            member = tarfile.TarInfo(f"package/dist/{name}")
            member.size = 2
            tar.addfile(member, io.BytesIO(b"ok"))
    with pytest.raises(ValueError, match="hash"):
        site.fetch_runtime(tmp_path / "vendor", archive)
    assert not (tmp_path / "vendor").exists()
    digest = base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()
    site.fetch_runtime(tmp_path / "vendor", archive, f"sha512-{digest}")
    assert (tmp_path / "vendor" / site.ORT_FILES[0]).read_bytes() == b"ok"
