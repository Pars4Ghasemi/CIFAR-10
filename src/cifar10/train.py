"""Training loop and CLI."""

from cifar10.config import Config


def fit(config: Config, *, resume: bool = False) -> dict:
    """Train; return {"best_val_accuracy", "best_epoch", "run_dir"}."""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
