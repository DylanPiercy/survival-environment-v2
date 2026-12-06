"""Vehicle agent behaviour and population initialisation."""

import random
from collections.abc import Mapping
from math import atan2, degrees, hypot
from typing import ClassVar, cast

import numpy as np
from numpy.typing import ArrayLike

from agent.models import AgentAttributes, AgentState
from agent.sensors import get_nearby_locations, get_vision_vectors
from environment import Track
from exceptions.errors import AgentError
from neural_network.neural_network import FeedForwardNeuralNetwork


class Car:
    """A racing agent with inherited attributes, runtime state and a brain."""

    INPUT_SIZE: ClassVar[int] = 9
    OUTPUT_SIZE: ClassVar[int] = 2

    def __init__(
        self, attributes: AgentAttributes, brain: FeedForwardNeuralNetwork
    ) -> None:
        """Initialise an agent with independent attributes and fresh state.

        Args:
            attributes: Inherited vehicle characteristics.
            brain: Neural network owned by this agent.

        Raises:
            AgentError: If the network does not accept eight sensor inputs and a speed input,
                and produce two control outputs.
        """
        if brain.n_inputs != self.INPUT_SIZE or brain.n_outputs != self.OUTPUT_SIZE:
            raise AgentError("A car requires nine network inputs and two outputs.")
        self.attributes = attributes.model_copy(deep=True)
        self.brain = brain
        self.state = AgentState(fuel_tank_volume=self.attributes.start_fuel_vol)

    def reset(self) -> None:
        """Reset runtime state without changing inherited attributes or the brain."""
        self.state = AgentState(fuel_tank_volume=self.attributes.start_fuel_vol)

    def _require_location(self) -> list[float]:
        """Return the current position or reject an unplaced agent."""
        if self.state.location is None:
            raise AgentError("The agent must be placed on the track first.")
        return self.state.location

    def update_coordinates(self, new_coordinates: ArrayLike) -> None:
        """Record a continuous position without rounding to pixel coordinates.

        Args:
            new_coordinates: Two finite coordinates in track array-axis order.

        Raises:
            AgentError: If coordinates are not two finite values.
        """
        coordinates = np.asarray(new_coordinates, dtype=np.float64)
        if coordinates.shape != (2,) or not np.all(np.isfinite(coordinates)):
            raise AgentError("Expected two finite position coordinates.")
        location = [
            float(cast(np.float64, coordinates[0])),
            float(cast(np.float64, coordinates[1])),
        ]
        self.state.location = location
        self.state.prev_location.append(location.copy())

    def make_decision(self, environment: Track) -> tuple[float, float]:
        """Generate signed controls from heading-relative sensors and speed.

        Args:
            environment: Track being observed.

        Returns:
            Steering and acceleration/braking commands in [-1, 1]. Negative
            steering turns left, positive steering turns right. Positive
            acceleration increases speed, negative acceleration brakes, and
            zero maintains speed.
        """
        sensor_distances = get_vision_vectors(
            environment, self._require_location(), self.state.current_heading
        )
        normalised_speed = max(
            0.0, min(1.0, self.state.current_speed / self.attributes.top_speed)
        )
        observations = np.concatenate((sensor_distances, [[normalised_speed]]), axis=1)
        output = self.brain(observations)
        steering = float(cast(np.float64, output[0, 0])) * 2.0 - 1.0
        acceleration = float(cast(np.float64, output[0, 1])) * 2.0 - 1.0
        return steering, acceleration

    def make_random_decision(
        self, environment: Track, iteration: int
    ) -> tuple[float, float]:
        """Convert a randomly selected nearby destination into vehicle controls.

        Args:
            environment: Track being observed.
            iteration: Current simulation iteration, starting at zero.

        Returns:
            Steering and acceleration/braking commands in [-1, 1]. If no
            nearby destination exists, request maximum braking.
        """
        location = self._require_location()
        destinations = get_nearby_locations(
            environment,
            location,
            self.attributes.view_range,
            initial_step=iteration == 0,
        )
        if not destinations:
            return 0.0, -1.0

        destination = random.choice(destinations)
        row_delta = destination[0] - location[0]
        column_delta = destination[1] - location[1]
        target_heading = degrees(atan2(column_delta, row_delta)) % 360
        heading_delta = (target_heading - self.state.current_heading + 180) % 360 - 180
        # The row-column heading convention increases counterclockwise.
        steering = -heading_delta / self.attributes.max_steering_angle
        steering = max(-1.0, min(1.0, steering))

        target_speed = min(hypot(row_delta, column_delta), self.attributes.top_speed)
        speed_delta = target_speed - self.state.current_speed
        if speed_delta >= 0:
            acceleration = speed_delta / self.attributes.max_acceleration
        else:
            braking_capacity = self.state.current_speed * self.attributes.max_braking
            acceleration = speed_delta / braking_capacity
        return steering, max(-1.0, min(1.0, acceleration))

    def speed_up(self, acceleration: float) -> None:
        """Increase speed and consume fuel by the supplied acceleration.

        Args:
            acceleration: Speed increase requested by the physics engine.
        """
        self.state.current_speed += acceleration
        self.state.fuel_tank_volume -= acceleration

    def speed_down(self, deceleration: float) -> None:
        """Reduce speed without allowing it to fall below zero.

        Args:
            deceleration: Speed decrease requested by the physics engine.
        """
        self.state.current_speed = max(0.0, self.state.current_speed - deceleration)

    def brake(self, braking: float) -> None:
        """Apply fractional braking to the current speed.

        Args:
            braking: Fraction of speed to remove.
        """
        self.state.current_speed *= 1 - braking

    def set_new_heading(self, angle_change: float) -> None:
        """Apply a heading change and normalise it to the range [0, 360).

        Args:
            angle_change: Signed change in heading in degrees.
        """
        self.state.current_heading = (self.state.current_heading + angle_change) % 360

    def __str__(self) -> str:
        """Return inherited characteristics and current fitness for display."""
        attributes = self.attributes
        return (
            f"Mass = {attributes.mass:g}, Top Speed = {attributes.top_speed:g}, "
            f"Max Acceleration = {attributes.max_acceleration:g}, "
            f"Max Braking = {attributes.max_braking:g}, Grip = {attributes.grip_strength:g}\n"
            f"Fuel Type = {attributes.fuel_type}, Fuel Volume = {self.state.fuel_tank_volume:g}, "
            f"Wheel Base = {attributes.wheel_base:g}, "
            f"Steer Angle = {attributes.max_steering_angle:g}\n"
            f"Fitness = {self.state.fitness:g}"
        )


def create_random_car(config: Mapping[str, int | str]) -> Car:
    """Create an agent with random inherited characteristics and a new network.

    Args:
        config: Hidden-layer size (n_h) and activation function. The input
            and output sizes are fixed by the car.

    Returns:
        A newly initialised car with the legacy initial speed.
    """
    fuel_type = random.choice(("petrol", "diesel"))
    speed_limit, acceleration_limit = (20, 7) if fuel_type == "petrol" else (15, 5)
    mass = random.randint(200, 2000)
    attributes = AgentAttributes(
        mass=mass,
        top_speed=random.randint(1, speed_limit),
        max_acceleration=random.randint(1, acceleration_limit),
        max_braking=random.uniform(min(mass / 2000, 0.9), 0.9),
        grip_strength=random.uniform(0.1, mass / 2000),
        fuel_type=fuel_type,
        start_fuel_vol=random.randint(50000, 100000),
        max_steering_angle=random.randint(1, 40),
        wheel_base=random.randint(1, 6),
    )
    brain = FeedForwardNeuralNetwork(
        Car.INPUT_SIZE,
        int(config["n_h"]),
        Car.OUTPUT_SIZE,
        activation=str(config["activation"]),
    )
    car = Car(attributes, brain)
    car.state.current_speed = attributes.max_acceleration
    return car
