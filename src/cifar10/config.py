"""Run configuration and CLI parsing."""

import argparse
from dataclasses import dataclass, fields

MODELS = ("resnet9", "linear")
DEVICES = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class Config:
    run_dir: str = "runs/default"
    data_dir: str = "data"
    model: str = "resnet9"  # "resnet9" | "linear"
    epochs: int = 24
    batch_size: int = 256
    max_lr: float = 0.2
    momentum: float = 0.9
    weight_decay: float = 5e-4
    pct_start: float = 0.2
    label_smoothing: float = 0.1
    augment: bool = True
    cutout: int = 8  # 0 disables
    val_size: int = 5000  # divisible by 10
    subset: int | None = None  # smoke runs
    seed: int = 42
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"


def parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    """Parse CLI arguments into (config, resume)."""
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 classifier.")
    choices = {"model": MODELS, "device": DEVICES}
    for field in fields(Config):
        flag = "--" + field.name.replace("_", "-")
        if field.name == "augment":
            parser.add_argument("--no-augment", dest="augment", action="store_false")
            continue
        parser.add_argument(
            flag,
            type=int if field.name == "subset" else type(field.default),
            default=field.default,
            choices=choices.get(field.name),
        )
    parser.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args(argv))
    resume = args.pop("resume")
    if args["val_size"] <= 0 or args["val_size"] % 10:
        parser.error("--val-size must be a positive multiple of 10")
    return Config(**args), resume
