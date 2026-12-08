"""Tests for config.models.

Run with `uv run pytest tests/config/test_models.py`.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from config import Config


def test_defaults() -> None:
    config = Config()
    assert config.simulation.population_size == 500
    assert config.neural_network.population_settings() == {
        "n_h": 16,
        "activation": "relu",
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"simulation": {"population_size": 0}},
        {"simulation": {"generations": True}},
        {"genetics": {"crossover_rate": 1.1}},
        {"genetics": {"keep_percentage": 0}},
        {"genetics": {"mutation_intensity": float("inf")}},
        {"neural_network": {"activation": "unknown"}},
        {"simulation": {"typo": True}},
        {"visualisation": {"refresh_rate": 0}},
        {"persistence": {"recording_interval": 0}},
    ],
)
def test_invalid_settings(settings: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(settings)


def test_configuration_is_frozen() -> None:
    config = Config()
    with pytest.raises(ValidationError, match="frozen"):
        config.simulation.generations = 2
