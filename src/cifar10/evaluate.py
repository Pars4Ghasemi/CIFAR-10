"""Final test-set evaluation of the best checkpoint."""

import argparse
from pathlib import Path

from cifar10 import checkpoint, data, engine, logs, models, runtime
from cifar10.config import DEVICES
from cifar10.contracts import EpochMetrics, Stats


def evaluate_test(
    run_dir: str, device: str = "auto", data_dir: str | None = None
) -> EpochMetrics:
    """Evaluate run_dir/best.pt on the test set and write test.json."""
    run_path = Path(run_dir)
    best_path = run_path / "best.pt"
    saved = checkpoint.read_checkpoint(best_path)
    config = saved["config"]
    target = runtime.select_device(device)

    model = models.build_model(config["model"]).to(target)
    checkpoint.load_checkpoint(best_path, model=model)
    stats = Stats(mean=tuple(saved["stats"]["mean"]), std=tuple(saved["stats"]["std"]))
    split = data.load_test(data_dir or config["data_dir"])
    metrics = engine.evaluate(
        model,
        data.iterate_batches(split, stats, config["batch_size"], target, train=False),
    )
    logs.write_json(
        run_path / "test.json",
        {
            "test_loss": metrics.loss,
            "test_accuracy": metrics.accuracy,
            "num_samples": metrics.num_samples,
            "epoch": saved["epoch"],
            "best_val_accuracy": saved["best_val_accuracy"],
        },
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate best.pt on the test set.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--data-dir", help="defaults to the run's data_dir")
    args = parser.parse_args(argv)
    metrics = evaluate_test(args.run_dir, args.device, args.data_dir)
    print(
        f"test_loss={metrics.loss:.4f} test_accuracy={metrics.accuracy:.4f} "
        f"n={metrics.num_samples}"
    )


if __name__ == "__main__":
    main()
