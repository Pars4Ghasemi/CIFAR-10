"""Device selection, seeding and environment information."""

import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def select_device(preference: str = "auto") -> torch.device:
    """Return the requested device; "auto" picks cuda, then mps, then cpu."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preference == "auto":
        return torch.device(next(name for name, ok in available.items() if ok))
    if preference not in available:
        raise ValueError(f"unknown device: {preference!r}")
    if not available[preference]:
        raise RuntimeError(f"device {preference!r} is not available")
    return torch.device(preference)


def seed_everything(seed: int) -> None:
    """Seed random, numpy and torch (all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def environment_info(device: torch.device) -> dict[str, str]:
    """Versions and platform details to log with a run."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "git_sha": _git_sha(),
    }


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()
