"""Tests for simulation result models.

Run with `uv run pytest tests/simulation/test_models.py`.
"""

import pytest
from pydantic import ValidationError

from agent import Car
from simulation.simulation import _record_generation


def test_result_attributes_are_immutable_and_independent(control_car: Car) -> None:
    result = _record_generation([control_car], 1, 0, 0.0, retain_routes=False)
    snapshot = result.best_agent.attributes
    original_mass = snapshot.mass
    control_car.attributes.mass += 100
    assert snapshot.mass == original_mass
    with pytest.raises(ValidationError, match="frozen"):
        snapshot.mass = 500
