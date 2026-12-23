"""uv run python -m cifar10.site"""

import argparse
import functools
from pathlib import Path

from cifar10.config import DEVICES
from cifar10.site import build, fetch_runtime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the static dashboard.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="site", type=Path)
    parser.add_argument("--device", default="cpu", choices=DEVICES)
    parser.add_argument(
        "--ort-archive", type=Path, help="local onnxruntime-web .tgz to reuse"
    )
    args = parser.parse_args(argv)
    runtime = functools.partial(fetch_runtime, archive=args.ort_archive)
    build(args.runs_dir, args.data_dir, args.out, device=args.device, runtime=runtime)
    print(f"site written to {args.out}")


if __name__ == "__main__":
    main()
