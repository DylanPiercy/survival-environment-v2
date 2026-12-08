"""Tests for physics.physics.

Run with `uv run pytest tests/physics/test_physics.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from agent import Car
from environment import Track
from exceptions import PhysicsError
from physics import apply_step


def test_acceleration_and_fuel(control_track: Track, control_car: Car) -> None:
    assert apply_step(control_car, control_track, (0, 1)) == (2, 0)
    assert control_car.state.current_speed == 2
    assert control_car.state.location == [22, 20]
    assert control_car.state.fuel_tank_volume == 96


def test_neutral_and_braking(control_track: Track, control_car: Car) -> None:
    control_car.state.current_speed = 4
    apply_step(control_car, control_track, (0, 0))
    assert control_car.state.current_speed == 4
    apply_step(control_car, control_track, (0, -0.5))
    assert control_car.state.current_speed == 3


def test_top_speed(control_track: Track, control_car: Car) -> None:
    control_car.state.current_speed = 4
    apply_step(control_car, control_track, (0, 1))
    assert control_car.state.current_speed == 5


@pytest.mark.parametrize(
    "use_physics, expected_speed", [(True, 0.15 * 9.80665), (False, 2.0)]
)
def test_acceleration_on_ice(
    control_track: Track,
    control_car: Car,
    use_physics: bool,
    expected_speed: float,
) -> None:
    control_car.update_coordinates([20, 25])
    apply_step(control_car, control_track, (0, 1), use_physics=use_physics)
    assert control_car.state.current_speed == pytest.approx(expected_speed)


@pytest.mark.parametrize("command", [-1.0, -0.5, 0.5, 1.0])
def test_steering_turns_in_commanded_direction(
    control_track: Track,
    control_car: Car,
    command: float,
) -> None:
    control_car.state.current_heading = 90
    apply_step(control_car, control_track, (command, 1))
    change = control_car.state.current_heading - 90
    assert change * -command > 0
    assert abs(change) < 90


def test_simple_steering_uses_maximum_angle(
    control_track: Track,
    control_car: Car,
) -> None:
    apply_step(control_car, control_track, (1, 1), use_physics=False)
    assert control_car.state.current_heading == 330


def test_steering_remains_finite_at_tiny_speed(
    control_track: Track,
    control_car: Car,
) -> None:
    control_car.state.current_speed = 1e-200
    apply_step(control_car, control_track, (1, 0))
    assert np.isfinite(control_car.state.current_heading)


@pytest.mark.parametrize("decision", [[1, 2], [0, 0, 0, 0], [0, np.nan], [np.inf, 0]])
def test_invalid_decisions_leave_state_unchanged(
    control_track: Track,
    control_car: Car,
    decision: list[float],
) -> None:
    before = control_car.state.model_copy(deep=True)
    with pytest.raises(PhysicsError):
        apply_step(control_car, control_track, decision)
    assert control_car.state == before


def test_empty_fuel_prevents_motion(control_track: Track, control_car: Car) -> None:
    control_car.state.fuel_tank_volume = 0
    assert apply_step(control_car, control_track, (0, 1)) == (0, 0)


def test_unplaced_car_cannot_move(control_track: Track, control_car: Car) -> None:
    control_car.reset()
    with pytest.raises(PhysicsError):
        apply_step(control_car, control_track, (0, 1))


def test_collision_remains_simulation_responsibility(
    control_track: Track,
    control_car: Car,
) -> None:
    control_car.state.current_speed = 4
    apply_step(control_car, control_track, (0, 1))
    assert control_car.state.location == [25, 20]
    assert not control_track.is_move_valid([20, 20], [25, 20])
    assert not control_car.state.has_crashed


@pytest.mark.parametrize("use_physics", [True, False])
def test_fractional_motion_accumulates(
    fractional_track: Track,
    fractional_car: Car,
    use_physics: bool,
) -> None:
    fractional_car.state.current_speed = 0.2
    for _ in range(5):
        displacement = apply_step(
            fractional_car, fractional_track, (0, 0), use_physics=use_physics
        )
        assert displacement[0] == pytest.approx(0.2)
    assert fractional_car.state.location == pytest.approx([6.0, 5.0])
    assert fractional_car.state.fuel_tank_volume == pytest.approx(99.0)
    assert fractional_car.state.prev_location[1][0] == pytest.approx(5.2)


def test_diagonal_motion(fractional_track: Track, fractional_car: Car) -> None:
    fractional_car.state.current_heading = 45.0
    fractional_car.state.current_speed = 0.4
    displacement = apply_step(fractional_car, fractional_track, (0, 0))
    assert float(np.linalg.norm(displacement)) == pytest.approx(0.4)
    np.testing.assert_allclose(
        np.asarray(fractional_car.state.location, dtype=np.float64),
        np.full(2, 5 + 0.4 / np.sqrt(2), dtype=np.float64),
    )
