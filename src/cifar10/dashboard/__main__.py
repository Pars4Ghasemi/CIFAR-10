"""uv run python -m cifar10.dashboard"""

import argparse

import uvicorn

from cifar10.config import DEVICES
from cifar10.dashboard.app import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the model inspector locally.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    app = create_app(args.runs_dir, args.data_dir, args.device)
    # Loopback only: there is no authentication.
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
