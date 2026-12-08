"""Tests for persistence.models.

Run with `uv run pytest tests/persistence/test_models.py`.
"""

from __future__ import annotations

import numpy as np

from agent import Car
from persistence.models import AgentStatus, Frame


def test_frame_capture_is_independent_of_agent_state(control_car: Car) -> None:
    frame = Frame.capture(1, 0, [control_car], 0.0)
    control_car.update_coordinates([21, 22])
    control_car.state.fitness = 2.0
    np.testing.assert_array_equal(frame.positions, [[20, 20]])
    np.testing.assert_array_equal(frame.fitness, [0])
    np.testing.assert_array_equal(frame.statuses, [AgentStatus.ACTIVE])
