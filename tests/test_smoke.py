"""Smoke tests: the package imports and the configured paths are consistent."""

from pathlib import Path

import pytest

from fraud_detection import config
from fraud_detection.data import load_raw


def test_load_raw_gives_clear_error_when_csv_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_raw(tmp_path / "missing.csv", use_cache=False)


def test_project_root_contains_pyproject() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


def test_data_dirs_are_inside_project() -> None:
    for path in (config.RAW_DATA_DIR, config.PROCESSED_DATA_DIR, config.MODELS_DIR):
        assert config.PROJECT_ROOT in path.parents


def test_seed_is_fixed() -> None:
    assert config.SEED == 42
