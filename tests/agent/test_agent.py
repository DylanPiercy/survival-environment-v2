"""Tests for agent.agent.

Run with `uv run pytest tests/agent/test_agent.py`.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from agent import Car, get_vision_vectors
from config import Config
from environment import Track
from exceptions import AgentError
from genetics import generate_population
from neural_network import FeedForwardNeuralNetwork


def test_speed_input(heading_track: Track, heading_location: list[int]) -> None:
    car = generate_population(1, Config().neural_network.population_settings())[0]
    assert isinstance(car, Car)
    assert car.brain.n_inputs == 9
    car.update_coordinates(heading_location)
    car.state.current_heading = 90
    car.state.current_speed = car.attributes.top_speed / 2
    with patch.object(
        type(car.brain), "__call__", return_value=np.full((1, 2), 0.5)
    ) as network:
        assert car.make_decision(heading_track) == (0.0, 0.0)
        observations = network.call_args.args[0]
        assert observations.shape == (1, 9)
        np.testing.assert_allclose(
            observations[:, :8], get_vision_vectors(heading_track, heading_location, 90)
        )
        assert float(observations[0, 8]) == pytest.approx(0.5)
        car.state.current_speed = car.attributes.top_speed * 2
        car.make_decision(heading_track)
        assert float(network.call_args.args[0][0, 8]) == 1.0


def test_network_outputs(control_track: Track, control_car: Car) -> None:
    for parameters in (*control_car.brain.weights, *control_car.brain.bias):
        parameters.fill(0)
    assert control_car.make_decision(control_track) == (0.0, 0.0)
    control_car.brain.bias[-1][:] = [np.log(3), -np.log(3)]
    np.testing.assert_allclose(control_car.make_decision(control_track), [0.5, -0.5])


def test_random_control_conversion(control_track: Track, control_car: Car) -> None:
    control_car.state.current_heading = 90
    with patch("agent.agent.get_nearby_locations", return_value=[[20, 24]]):
        assert control_car.make_random_decision(control_track, 1) == (0.0, 1.0)
    with patch("agent.agent.get_nearby_locations", return_value=[]):
        assert control_car.make_random_decision(control_track, 1) == (0.0, -1.0)


def test_car_rejects_incompatible_network(control_car: Car) -> None:
    with pytest.raises(AgentError):
        Car(control_car.attributes, FeedForwardNeuralNetwork(9, 4, 4))
