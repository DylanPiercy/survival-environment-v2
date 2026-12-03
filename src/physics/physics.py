"""Discrete vehicle movement with acceleration, braking and steering limits."""

from math import atan2, cos, degrees, hypot, isfinite, radians, sin, tan

import numpy as np
from numpy.typing import ArrayLike, NDArray

from agent import AgentState, Car
from environment import Track

# Legacy simulation units: one tick is one time unit and distances are pixels.
# Gravity is a tuning constant in these units, not a calibrated SI conversion.
_GRAVITY = 9.80665


def _calculate_speed(
    current_speed: float,
    requested_speed: float,
    top_speed: float,
    max_acceleration: float,
    max_braking: float,
    traction: float,
) -> float:
    """Calculate speed after applying acceleration and braking limits.

    Args:
        current_speed: Speed at the beginning of the tick.
        requested_speed: Target travel distance per tick.
        top_speed: Maximum vehicle speed.
        max_acceleration: Maximum speed increase per tick.
        max_braking: Maximum fraction of speed removed per tick.
        traction: Maximum acceleration or deceleration provided by grip.

    Returns:
        Speed for the next movement, bounded by the vehicle's top speed.
    """
    current_speed = min(current_speed, top_speed)
    target_speed = min(requested_speed, top_speed)
    if target_speed >= current_speed:
        return min(target_speed, current_speed + min(max_acceleration, traction))

    braking_limit = min(current_speed * max_braking, traction)
    return max(target_speed, current_speed - braking_limit)


def _calculate_heading(
    current_heading: float,
    requested_heading: float,
    travel_distance: float,
    wheelbase: float,
    max_steering_angle: float,
    traction: float,
) -> float:
    """Limit heading changes using steering geometry and available grip.

    Args:
        current_heading: Existing heading in degrees.
        requested_heading: Desired heading in degrees.
        travel_distance: Distance travelled during the tick.
        wheelbase: Distance between vehicle axles in simulation units.
        max_steering_angle: Maximum wheel steering angle in degrees.
        traction: Maximum lateral acceleration provided by grip.

    Returns:
        Updated heading in degrees within the range [0, 360).
    """
    if travel_distance == 0:
        return current_heading % 360

    # Bicycle-model curvature, additionally limited by lateral acceleration.
    steering_curvature = tan(radians(max_steering_angle)) / wheelbase
    steering_turn = steering_curvature * travel_distance
    grip_turn = traction / travel_distance
    maximum_turn = degrees(min(steering_turn, grip_turn))
    requested_turn = (requested_heading - current_heading + 180) % 360 - 180
    heading_change = max(-maximum_turn, min(requested_turn, maximum_turn))
    return (current_heading + heading_change) % 360


def _validate_decision(decision: ArrayLike) -> NDArray[np.float64]:
    """Validate and convert a four-direction movement command.

    Args:
        decision: Relative movement in left, right, up, down order.

    Returns:
        Validated movement components.

    Raises:
        ValueError: If the command has an invalid shape or values.
    """
    movement = np.asarray(decision, dtype=np.float64)
    if (
        movement.shape != (4,)
        or not np.all(np.isfinite(movement))
        or np.any(movement < 0)
    ):
        raise ValueError("Expected four finite, non-negative movement components.")
    return movement


def _validate_state(state: AgentState) -> list[int]:
    """Validate the agent's starting state.

    Args:
        state: Current runtime state of the agent.

    Returns:
        Current location on the track.

    Raises:
        ValueError: If the agent is unplaced or its movement state is invalid.
    """
    location = state.location
    if location is None:
        raise ValueError("The agent must be placed on the track first.")
    if (
        not isfinite(state.current_speed)
        or state.current_speed < 0
        or not isfinite(state.current_heading)
        or not isfinite(state.fuel_tank_volume)
    ):
        raise ValueError("The agent has an invalid speed, heading or fuel volume.")
    return location


def _calculate_requested_motion(
    movement: NDArray[np.float64], current_heading: float
) -> tuple[float, float]:
    """Convert a directional command into a target speed and heading.

    Args:
        movement: Validated movement components in left, right, up, down order.
        current_heading: Existing heading in degrees, retained when stationary.

    Returns:
        Requested speed and heading in degrees.

    Raises:
        ValueError: If the requested movement distance is not finite.
    """
    left, right, up, down = map(float, movement)
    first_delta = right - left
    second_delta = down - up
    requested_speed = hypot(first_delta, second_delta)
    if not isfinite(requested_speed):
        raise ValueError("The requested movement distance must be finite.")
    requested_heading = (
        degrees(atan2(second_delta, first_delta)) % 360
        if requested_speed > 0
        else current_heading
    )
    return requested_speed, requested_heading


def _calculate_displacement(speed: float, heading: float) -> tuple[int, int]:
    """Convert continuous movement into integer pixel displacement.

    Args:
        speed: Travel distance per tick.
        heading: Direction of travel in degrees.

    Returns:
        Displacement along the first and second track coordinates.
    """
    heading_radians = radians(heading)
    return round(speed * cos(heading_radians)), round(speed * sin(heading_radians))


def _update_agent_state(
    agent: Car,
    location: list[int],
    displacement: tuple[int, int],
    speed: float,
    heading: float,
) -> None:
    """Apply calculated movement and fuel consumption to the agent.

    Args:
        agent: Agent to update.
        location: Starting track coordinates.
        displacement: Integer movement along both track coordinates.
        speed: Updated speed.
        heading: Updated heading in degrees.
    """
    state = agent.state
    first_step, second_step = displacement
    destination = [location[0] + first_step, location[1] + second_step]

    # Retain the legacy fuel proxy: movement plus positive acceleration.
    fuel_consumption = (
        abs(first_step) + abs(second_step) + max(0.0, speed - state.current_speed)
    )
    agent.update_coordinates(destination)
    state.current_speed = speed
    state.current_heading = heading
    state.fuel_tank_volume = max(0.0, state.fuel_tank_volume - fuel_consumption)


def apply_step(agent: Car, environment: Track, decision: ArrayLike) -> list[int]:
    """Apply one physics-controlled movement to an agent.

    Decisions use the existing left, right, up, down output order. The first
    coordinate is changed by right minus left, and the second by down minus
    up. Heading zero points along the positive first coordinate; 90 degrees
    points along the positive second coordinate.

    The motion model approximates each tick as a straight segment at the
    updated heading. Position is rounded to integer pixels, while speed and
    heading retain continuous values. The simulation must validate the full
    segment and handle collisions, checkpoint progression and fuel exhaustion.

    Args:
        agent: Agent whose position, speed, heading and fuel will be updated.
        environment: Track providing the surface friction coefficient.
        decision: Four finite, non-negative relative movement components.

    Returns:
        The applied integer movement in left, right, up, down order.

    Raises:
        ValueError: If the decision or starting vehicle state is invalid,
            or the agent is not positioned on a traversable track pixel.
    """
    movement = _validate_decision(decision)
    state = agent.state
    attributes = agent.attributes
    location = _validate_state(state)

    if state.fuel_tank_volume <= 0 or state.has_crashed or state.is_finished:
        return [0, 0, 0, 0]

    friction = environment.get_friction_coefficient(location)
    requested_speed, requested_heading = _calculate_requested_motion(
        movement, state.current_heading
    )
    traction = attributes.grip_strength * friction * _GRAVITY
    speed = _calculate_speed(
        state.current_speed,
        requested_speed,
        attributes.top_speed,
        attributes.max_acceleration,
        attributes.max_braking,
        traction,
    )
    heading = _calculate_heading(
        state.current_heading,
        requested_heading,
        speed,
        attributes.wheel_base,
        attributes.max_steering_angle,
        traction,
    )
    displacement = _calculate_displacement(speed, heading)
    _update_agent_state(agent, location, displacement, speed, heading)

    first_step, second_step = displacement
    return [
        max(-first_step, 0),
        max(first_step, 0),
        max(-second_step, 0),
        max(second_step, 0),
    ]
