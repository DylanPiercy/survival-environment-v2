"""Vehicle agent behaviour and population initialisation."""

import random
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from agent.models import AgentAttributes, AgentState
from agent.sensors import get_nearby_locations, get_vision_vectors
from environment import Track
from neural_network.neural_network import FeedForwardNeuralNetwork


class Car:
    """A racing agent with inherited attributes, runtime state and a brain."""

    def __init__(
        self, attributes: AgentAttributes, brain: FeedForwardNeuralNetwork
    ) -> None:
        """Initialise an agent with independent attributes and fresh state.

        Args:
            attributes: Inherited vehicle characteristics.
            brain: Neural network owned by this agent.

        Raises:
            ValueError: If the network does not accept eight sensor inputs
                and produce four movement outputs.
        """
        if brain.n_inputs != 8 or brain.n_outputs != 4:
            raise ValueError("A car requires eight network inputs and four outputs.")
        self.attributes = attributes.model_copy(deep=True)
        self.brain = brain
        self.state = AgentState(fuel_tank_volume=self.attributes.start_fuel_vol)

    def reset(self) -> None:
        """Reset runtime state without changing inherited attributes or the brain."""
        self.state = AgentState(fuel_tank_volume=self.attributes.start_fuel_vol)

    def _require_location(self) -> list[int]:
        """Return the current position or reject an unplaced agent."""
        if self.state.location is None:
            raise ValueError("The agent must be placed on the track first.")
        return self.state.location

    def update_coordinates(self, new_coordinates: ArrayLike) -> None:
        """Record a new position using the legacy integer coordinate convention.

        Args:
            new_coordinates: Two finite coordinates in track array-axis order.

        Raises:
            ValueError: If coordinates are not two finite values.
        """
        coordinates = np.asarray(new_coordinates, dtype=np.float64)
        if coordinates.shape != (2,) or not np.all(np.isfinite(coordinates)):
            raise ValueError("Expected two finite position coordinates.")
        location = [int(coordinates[0]), int(coordinates[1])]
        self.state.location = location
        self.state.prev_location.append(location.copy())

    def update(self, move: ArrayLike) -> None:
        """Apply movement and update the legacy speed and fuel calculations.

        Args:
            move: Four movement components ordered left, right, up and down.

        Raises:
            ValueError: If the movement is invalid or the agent has no position.
        """
        location = self._require_location()
        movement = np.asarray(move, dtype=np.float64)
        if movement.shape != (4,) or not np.all(np.isfinite(movement)):
            raise ValueError("Expected four finite movement components.")
        left, right, up, down = map(float, movement)
        self.update_coordinates([location[0] - left + right, location[1] - up + down])
        self.state.current_speed += up - down
        self.state.fuel_tank_volume -= left + right + up + down

    def make_decision(self, environment: Track) -> NDArray[np.float64]:
        """Generate movement from the neural network's sensor observations.

        Args:
            environment: Track being observed.

        Returns:
            Four rounded movement components ordered left, right, up and down.
        """
        observations = get_vision_vectors(environment, self._require_location())
        output = self.brain(observations)
        return np.round(output[0] * self.attributes.view_range)

    def make_random_decision(self, environment: Track, iteration: int) -> list[int]:
        """Choose a valid nearby destination using the legacy random policy.

        Args:
            environment: Track being observed.
            iteration: Current simulation iteration, starting at zero.

        Returns:
            Four movement components ordered left, right, up and down.
            A stationary move is returned if no destination is available.
        """
        location = self._require_location()
        destinations = get_nearby_locations(
            environment,
            location,
            self.attributes.view_range,
            initial_step=iteration == 0,
        )
        if not destinations:
            return [0, 0, 0, 0]
        destination = random.choice(destinations)
        first_delta = destination[0] - location[0]
        second_delta = destination[1] - location[1]
        return [
            max(-first_delta, 0),
            max(first_delta, 0),
            max(-second_delta, 0),
            max(second_delta, 0),
        ]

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
        config: Network settings using the legacy n_in, n_h, n_out and
            activation keys.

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
        int(config["n_in"]),
        int(config["n_h"]),
        int(config["n_out"]),
        activation=str(config["activation"]),
    )
    car = Car(attributes, brain)
    car.state.current_speed = attributes.max_acceleration
    return car
