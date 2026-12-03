"""Regression tests for physics-controlled agent movement."""

import unittest

import numpy as np

from agent.agent import Car
from agent.models import AgentAttributes
from environment.environment import Track
from environment.models import TrackData
from neural_network.neural_network import FeedForwardNeuralNetwork
from physics.physics import apply_step


class PhysicsTests(unittest.TestCase):
    """Test vehicle movement against a synthetic track."""

    def setUp(self) -> None:
        pixels = np.full((50, 50), 255, dtype=np.uint8)
        pixels[0, :12] = np.arange(200, 212, dtype=np.uint8)
        pixels[20, 25] = 4
        pixels[23, 20] = 0
        self.track = Track(TrackData(pixels=pixels))
        attributes = AgentAttributes(
            mass=1000,
            top_speed=5,
            max_acceleration=2,
            max_braking=0.5,
            grip_strength=1,
            fuel_type="petrol",
            start_fuel_vol=100,
            max_steering_angle=30,
            wheel_base=2,
        )
        self.car = Car(attributes, FeedForwardNeuralNetwork(8, 4, 4))
        self.car.update_coordinates([20, 20])

    def test_acceleration_and_fuel(self) -> None:
        self.assertEqual(apply_step(self.car, self.track, [0, 10, 0, 0]), [0, 2, 0, 0])
        self.assertEqual(self.car.state.current_speed, 2)
        self.assertEqual(self.car.state.location, [22, 20])
        self.assertEqual(self.car.state.fuel_tank_volume, 96)
        self.assertEqual(len(self.car.state.prev_location), 2)

    def test_top_speed(self) -> None:
        self.car.state.current_speed = 4
        apply_step(self.car, self.track, [0, 20, 0, 0])
        self.assertEqual(self.car.state.current_speed, 5)

    def test_braking_preserves_momentum(self) -> None:
        self.car.state.current_speed = 4
        apply_step(self.car, self.track, [0, 0, 0, 0])
        self.assertEqual(self.car.state.current_speed, 2)
        self.assertEqual(self.car.state.location, [22, 20])

    def test_ice_limits_acceleration(self) -> None:
        self.car.update_coordinates([20, 25])
        apply_step(self.car, self.track, [0, 10, 0, 0])
        self.assertAlmostEqual(self.car.state.current_speed, 0.15 * 9.80665)

    def test_steering_is_limited(self) -> None:
        apply_step(self.car, self.track, [0, 0, 0, 10])
        self.assertGreater(self.car.state.current_heading, 0)
        self.assertLess(self.car.state.current_heading, 90)

    def test_heading_wraps_shortest_way(self) -> None:
        self.car.state.current_heading = 350
        apply_step(self.car, self.track, [0, 10, 0, 0])
        self.assertAlmostEqual(self.car.state.current_heading, 0)

    def test_collision_is_left_to_simulation(self) -> None:
        self.car.state.current_speed = 4
        start = self.car.state.location.copy()
        apply_step(self.car, self.track, [0, 5, 0, 0])
        self.assertEqual(self.car.state.location, [25, 20])
        self.assertFalse(self.track.is_move_valid(start, self.car.state.location))
        self.assertFalse(self.car.state.has_crashed)

    def test_invalid_decisions_do_not_mutate_state(self) -> None:
        before = self.car.state.model_copy(deep=True)
        for decision in ([1, 2], [0, -1, 0, 0], [0, np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                apply_step(self.car, self.track, decision)
            self.assertEqual(self.car.state, before)

    def test_empty_fuel(self) -> None:
        self.car.state.fuel_tank_volume = 0
        self.assertEqual(apply_step(self.car, self.track, [0, 5, 0, 0]), [0, 0, 0, 0])
        self.assertEqual(self.car.state.location, [20, 20])

    def test_unplaced_agent(self) -> None:
        self.car.reset()
        with self.assertRaises(ValueError):
            apply_step(self.car, self.track, [0, 5, 0, 0])


if __name__ == "__main__":
    unittest.main()
