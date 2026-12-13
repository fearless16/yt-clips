"""Fake failures from tests must not land in logs/pipeline.log, the record of real runs."""

from pathlib import Path

from utils.config import load_config
from utils.logger import JsonFileHandler, get_logger


def _files(logger):
    return {Path(h._file.name).name for h in logger.handlers if isinstance(h, JsonFileHandler)}


def test_the_configured_log_is_redirected_during_tests():
    logger = get_logger("log_isolation_configured", load_config()["logging"]["log_file"])
    assert _files(logger) == {"tests.log"}


def test_a_log_file_a_test_asks_for_is_kept(tmp_path):
    logger = get_logger("log_isolation_own", str(tmp_path / "own.log"))
    try:
        assert _files(logger) == {"own.log"}
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
