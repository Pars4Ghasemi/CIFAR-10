import pytest

from cifar10.config import Config, parse_args


def test_defaults() -> None:
    assert parse_args([]) == (Config(), False)


def test_flags_override_defaults() -> None:
    config, resume = parse_args(
        ["--run-dir", "runs/x", "--model", "linear", "--max-lr", "0.01"]
        + ["--subset", "64", "--no-augment", "--resume"]
    )
    assert resume
    assert config == Config(
        run_dir="runs/x", model="linear", max_lr=0.01, subset=64, augment=False
    )


@pytest.mark.parametrize("argv", [["--val-size", "25"], ["--model", "vgg"]])
def test_invalid_values_exit(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(argv)
