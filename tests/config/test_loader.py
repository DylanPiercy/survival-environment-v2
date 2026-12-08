"""Tests for config.loader.

Run with `uv run pytest tests/config/test_loader.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import load_config
from exceptions import ConfigurationError


def test_relative_paths_resolve_against_configuration_directory(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text(
        "environment:\n  track_path: tracks/training_track.bmp\npersistence:\n  output_directory: runs\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.environment.track_path == tmp_path / "tracks" / "training_track.bmp"
    assert config.persistence.output_directory == tmp_path / "runs"


def test_partial_settings_preserve_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text("simulation:\n  generations: 2\n", encoding="utf-8")
    config = load_config(path)
    assert config.simulation.generations == 2
    assert config.simulation.population_size == 500


@pytest.mark.parametrize(
    "contents", ["[1, 2]", "simulation: [", "simulation:\n  population_size: 0\n"]
)
def test_invalid_yaml_or_settings_raise_configuration_error(
    tmp_path: Path,
    contents: str,
) -> None:
    path = tmp_path / "config.yml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(path)


def test_missing_file_preserves_cause(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as captured:
        load_config(tmp_path / "missing.yml")
    assert isinstance(captured.value.__cause__, FileNotFoundError)


def test_empty_file_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.touch()
    assert load_config(path).simulation.generations == 20
