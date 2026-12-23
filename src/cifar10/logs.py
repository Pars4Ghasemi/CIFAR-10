"""Run logging and metrics files."""

import logging
from pathlib import Path


def setup_logging(run_dir: Path) -> logging.Logger:
    """Log to console and run_dir/train.log, without duplicate handlers."""
    raise NotImplementedError


def write_json(path: Path, payload: dict) -> None:
    raise NotImplementedError


def append_metrics(path: Path, record: dict) -> None:
    """Append one JSON line and flush."""
    raise NotImplementedError
