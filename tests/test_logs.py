import json
from pathlib import Path

from cifar10.logs import append_metrics, setup_logging, write_json


def test_logger_writes_file_once_per_message(tmp_path: Path) -> None:
    setup_logging(tmp_path / "a")
    logger = setup_logging(tmp_path / "a")
    logger.info("hello")
    assert len(logger.handlers) == 2
    assert (tmp_path / "a" / "train.log").read_text().count("hello") == 1


def test_json_and_metrics_files(tmp_path: Path) -> None:
    write_json(tmp_path / "config.json", {"seed": 1})
    assert json.loads((tmp_path / "config.json").read_text()) == {"seed": 1}
    metrics = tmp_path / "metrics.jsonl"
    append_metrics(metrics, {"epoch": 1})
    append_metrics(metrics, {"epoch": 2})
    lines = metrics.read_text().splitlines()
    assert [json.loads(line)["epoch"] for line in lines] == [1, 2]
