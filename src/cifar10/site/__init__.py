"""Build a browser-only copy of the dashboard for static hosting."""

import base64
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

import onnx
import torch

from cifar10 import checkpoint, models
from cifar10.dashboard.inference import CLASSES, Inspector, Unavailable

ORT_VERSION = "1.31.1"
ORT_URL = (
    f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
)
ORT_INTEGRITY = (
    "sha512-5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPd"
    "SQeS7NmuZPXrQ73k82URw=="
)
ORT_FILES = (
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
)
SAMPLES_PER_CELL = 12

_HERE = Path(__file__).parent
_DASHBOARD = _HERE.parent / "dashboard" / "static"
_CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
    "worker-src 'self' blob:; img-src 'self' blob: data:"
)


def fetch_runtime(
    out: Path, archive: Path | None = None, integrity: str = ORT_INTEGRITY
) -> None:
    """Put the pinned ONNX Runtime Web files in out, after checking their hash."""
    if archive is None:
        with urllib.request.urlopen(ORT_URL, timeout=120) as response:
            content = response.read()
    else:
        content = archive.read_bytes()
    digest = base64.b64encode(hashlib.sha512(content).digest()).decode()
    if f"sha512-{digest}" != integrity:
        raise ValueError("onnxruntime-web archive does not match the pinned hash")
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as tar:
        # Only these named members are read, so archive paths are never trusted.
        for name in ORT_FILES:
            member = tar.extractfile(f"package/dist/{name}")
            if member is None:
                raise ValueError(f"{name} is missing from the archive")
            (out / name).write_bytes(member.read())
    (out / "LICENSE.txt").write_text(
        f"onnxruntime-web {ORT_VERSION}, MIT License, (c) Microsoft Corporation.\n"
        "https://github.com/microsoft/onnxruntime/blob/main/LICENSE\n"
    )


def export_onnx(checkpoint_path: Path, out: Path) -> None:
    """Export a checkpoint's model as a single ONNX file with a dynamic batch."""
    saved = checkpoint.read_checkpoint(checkpoint_path)
    model = models.build_model(saved["config"]["model"])
    model.load_state_dict(saved["model"])
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(2, 3, 32, 32),),
        out,
        input_names=["x"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    _strip_metadata(out)


def _strip_metadata(path: Path) -> None:
    """The exporter records stack traces with local paths; they must not ship."""
    proto = onnx.load(path)
    graph = proto.graph
    items = [proto, graph, *graph.node, *graph.input, *graph.output]
    items += [*graph.value_info, *graph.initializer]
    for item in items:
        del item.metadata_props[:]
        item.doc_string = ""
    onnx.save(proto, path)


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))


def _page(html: str) -> str:
    """Add what only the static copy needs to the dashboard page."""
    replacements = {
        '<meta charset="utf-8">': (
            '<meta charset="utf-8">\n  <meta http-equiv="Content-Security-Policy" '
            f'content="{_CSP}">'
        ),
        "than the test score.\n  </p>": (
            "than the test score.\n    <strong>Everything runs in your browser: your "
            "images are never uploaded.</strong>\n    The first ResNet-9 prediction "
            "downloads about 26 MB.\n  </p>"
        ),
        "</main>": (
            '</main>\n  <p class="notice">Source: <a href='
            '"https://github.com/Pars4Ghasemi/CIFAR-10">GitHub</a>. Test images are '
            "from CIFAR-10 (Krizhevsky, 2009).</p>"
        ),
    }
    for old, new in replacements.items():
        if html.count(old) != 1:
            raise ValueError(f"dashboard page changed; cannot find {old!r}")
        html = html.replace(old, new)
    return html


def _prepare(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        # Never wipe a directory this builder did not create.
        if not (out / ".nojekyll").is_file():
            raise ValueError(f"{out} is not empty and is not a previous site build")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").touch()


def build(
    runs_dir: str,
    data_dir: str,
    out: Path,
    *,
    device: str = "cpu",
    runtime: Callable[[Path], None] = fetch_runtime,
) -> None:
    """Write the static site for every full run under runs_dir into out."""
    inspector = Inspector(runs_dir, data_dir, device)
    listed = inspector.list_models()
    if not listed:
        raise ValueError(f"no trained runs found in {runs_dir}")
    _prepare(out)
    for folder in ("static", "data", "models", "vendor"):
        (out / folder).mkdir()

    (out / "index.html").write_text(_page((_DASHBOARD / "index.html").read_text()))
    for name in ("app.js", "style.css"):
        shutil.copy(_DASHBOARD / name, out / "static" / name)
    shutil.copy(_HERE / "backend.js", out / "static" / "backend.js")
    runtime(out / "vendor")

    history = inspector.metrics()
    for entry in listed:
        name = entry["name"]
        path = Path(runs_dir) / name / "best.pt"
        export_onnx(path, out / "models" / f"{name}.onnx")
        entry.update(checkpoint.read_checkpoint(path)["stats"])
        _write_test_views(inspector, name, out / "data")
    _write(out / "data" / "site.json", {"classes": CLASSES, "models": listed})
    _write(
        out / "data" / "metrics.json",
        {entry["name"]: history[entry["name"]] for entry in listed},
    )


def _write_test_views(inspector: Inspector, name: str, out: Path) -> None:
    try:
        confusion = inspector.confusion(name)
    except Unavailable:
        # The message from the server would contain local paths.
        _write(out / f"confusion-{name}.json", {"unavailable": True})
        return
    _write(out / f"confusion-{name}.json", confusion)
    for truth in range(len(CLASSES)):
        cells = []
        for pred in range(len(CLASSES)):
            found = inspector.samples(name, truth, pred, SAMPLES_PER_CELL)
            for item in found:
                item["pixels"] = base64.b64encode(item["pixels"]).decode("ascii")
            cells.append(found)
        _write(out / f"samples-{name}-{truth}.json", cells)
