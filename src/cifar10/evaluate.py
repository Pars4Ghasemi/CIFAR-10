"""Final test-set evaluation of the best checkpoint."""

from cifar10.contracts import EpochMetrics


def evaluate_test(
    run_dir: str, device: str = "auto", data_dir: str | None = None
) -> EpochMetrics:
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
