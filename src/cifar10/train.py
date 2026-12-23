"""Training loop and CLI."""

import time
from dataclasses import asdict
from pathlib import Path

from cifar10 import checkpoint, data, engine, logs, models, runtime
from cifar10.config import Config, parse_args

# Fields that may differ between a run and its resumption.
RESUMABLE_FIELDS = ("run_dir", "data_dir", "device")


def _check_resume_config(saved: dict, config: Config) -> None:
    current = asdict(config)
    changed = sorted(
        key
        for key in current.keys() | saved.keys()
        if key not in RESUMABLE_FIELDS and current.get(key) != saved.get(key)
    )
    if changed:
        raise ValueError(f"cannot resume, config differs in: {', '.join(changed)}")


def fit(config: Config, *, resume: bool = False) -> dict:
    """Train; return {"best_val_accuracy", "best_epoch", "run_dir"}."""
    run_dir = Path(config.run_dir)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    if resume:
        # Checked before anything is built, so a mismatch fails with a clear error.
        _check_resume_config(checkpoint.read_checkpoint(last_path)["config"], config)
    elif last_path.exists():
        raise FileExistsError(
            f"{last_path} exists; pass --resume or choose another --run-dir"
        )

    logger = logs.setup_logging(run_dir)
    runtime.seed_everything(config.seed)
    device = runtime.select_device(config.device)

    train_split, val_split = data.load_train_val(
        config.data_dir, config.val_size, config.seed, config.subset
    )
    stats = data.compute_stats(train_split)
    steps_per_epoch = data.num_batches(train_split, config.batch_size, train=True)
    if steps_per_epoch < 1:
        raise ValueError("train split is smaller than one batch")

    model = models.build_model(config.model).to(device)
    optimizer = engine.build_optimizer(model, config)
    scheduler = engine.build_scheduler(optimizer, config, steps_per_epoch)

    start_epoch, best_accuracy, best_epoch = 1, -1.0, 0
    if resume:
        state = checkpoint.load_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            restore_rng=True,
        )
        start_epoch = state["epoch"] + 1
        best_accuracy = state["best_val_accuracy"]
        best_epoch = state["best_epoch"]

    environment = runtime.environment_info(device)
    logs.write_json(run_dir / "config.json", asdict(config))
    logs.write_json(run_dir / "env.json", environment)
    logger.info("config: %s", asdict(config))
    logger.info("environment: %s", environment)
    logger.info(
        "model=%s parameters=%d train=%d val=%d steps_per_epoch=%d start_epoch=%d",
        config.model,
        models.count_parameters(model),
        len(train_split.labels),
        len(val_split.labels),
        steps_per_epoch,
        start_epoch,
    )

    for epoch in range(start_epoch, config.epochs + 1):
        started = time.perf_counter()
        train_metrics = engine.train_one_epoch(
            model,
            data.iterate_batches(
                train_split,
                stats,
                config.batch_size,
                device,
                train=True,
                augment=config.augment,
                cutout=config.cutout,
                seed=config.seed,
                epoch=epoch,
            ),
            optimizer,
            scheduler,
            label_smoothing=config.label_smoothing,
        )
        val_metrics = engine.evaluate(
            model,
            data.iterate_batches(
                val_split, stats, config.batch_size, device, train=False
            ),
        )

        improved = val_metrics.accuracy > best_accuracy
        if improved:
            best_accuracy, best_epoch = val_metrics.accuracy, epoch
        # best.pt first: last.pt must never record a best that was not written.
        for path in ([best_path] if improved else []) + [last_path]:
            checkpoint.save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_accuracy=best_accuracy,
                best_epoch=best_epoch,
                config=config,
                stats=stats,
            )

        record = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_accuracy": train_metrics.accuracy,
            "val_loss": val_metrics.loss,
            "val_accuracy": val_metrics.accuracy,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
            "best_val_accuracy": best_accuracy,
        }
        logs.append_metrics(run_dir / "metrics.jsonl", record)
        logger.info(
            "epoch %d/%d train_loss=%.4f train_acc=%.4f val_loss=%.4f "
            "val_acc=%.4f best=%.4f lr=%.2e seconds=%.1f",
            epoch,
            config.epochs,
            record["train_loss"],
            record["train_accuracy"],
            record["val_loss"],
            record["val_accuracy"],
            best_accuracy,
            record["lr"],
            record["seconds"],
        )

    return {
        "best_val_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "run_dir": str(run_dir),
    }


def main(argv: list[str] | None = None) -> None:
    config, resume = parse_args(argv)
    fit(config, resume=resume)


if __name__ == "__main__":
    main()
