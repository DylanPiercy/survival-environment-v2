"""Continuous vehicle movement with acceleration, braking and steering limits."""

from math import cos, degrees, isfinite, radians, sin, tan
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from agent import AgentState, Car
from environment import Track
from exceptions.errors import PhysicsError

# Legacy simulation units: one tick is one time unit and distances are pixels.
# Gravity is a tuning constant in these units, not a calibrated SI conversion.
_GRAVITY = 9.80665


def _calculate_speed(
    current_speed: float,
    acceleration: float,
    top_speed: float,
    max_acceleration: float,
    max_braking: float,
    traction: float,
) -> float:
    """Calculate speed from a signed acceleration/braking command.

    Args:
        current_speed: Speed at the beginning of the tick.
        acceleration: Command in [-1, 1]; negative values apply braking.
        top_speed: Maximum vehicle speed.
        max_acceleration: Maximum speed increase per tick.
        max_braking: Maximum fraction of speed removed per tick.
        traction: Maximum acceleration or deceleration provided by grip.
            Infinity disables the traction limit.

    Returns:
        Non-negative speed bounded by the vehicle's top speed.
    """
    current_speed = min(current_speed, top_speed)
    if acceleration >= 0:
        speed_increase = min(acceleration * max_acceleration, traction)
        return min(top_speed, current_speed + speed_increase)

    braking = min(-acceleration * current_speed * max_braking, traction)
    return max(0.0, current_speed - braking)


def _calculate_heading(
    current_heading: float,
    steering: float,
    travel_distance: float,
    wheelbase: float,
    max_steering_angle: float,
    traction: float,
) -> float:
    """Apply a signed steering command using bicycle-model geometry.

    Args:
        current_heading: Existing heading in degrees.
        steering: Command in [-1, 1], positive for a right turn.
        travel_distance: Distance travelled during the tick.
        wheelbase: Distance between vehicle axles in simulation units.
        max_steering_angle: Maximum wheel steering angle in degrees.
        traction: Maximum lateral acceleration provided by grip.

    Returns:
        Updated heading in degrees within [0, 360).
    """
    if travel_distance == 0 or steering == 0:
        return current_heading % 360

    # A wheel angle of exactly 90 degrees is singular in the bicycle model.
    steering_angle = steering * min(max_steering_angle, 89.9)
    curvature = tan(radians(steering_angle)) / wheelbase
    steering_turn = curvature * travel_distance
    # Avoid squaring tiny travel distances, which can underflow to zero.
    grip_turn = traction / travel_distance
    heading_change = degrees(max(-grip_turn, min(steering_turn, grip_turn)))
    return (current_heading - heading_change) % 360


def _validate_decision(decision: ArrayLike) -> tuple[float, float]:
    """Validate and convert a signed steering/acceleration command.

    Args:
        decision: Steering and acceleration/braking in [-1, 1].

    Returns:
        Validated steering and acceleration commands.

    Raises:
        PhysicsError: If the command has an invalid shape or values.
    """
    controls = np.asarray(decision, dtype=np.float64)
    if (
        controls.shape != (2,)
        or not np.all(np.isfinite(controls))
        or np.any(np.abs(controls) > 1)
    ):
        raise PhysicsError("Expected two finite control values in the range [-1, 1].")
    return float(cast(np.float64, controls[0])), float(cast(np.float64, controls[1]))


def _validate_state(state: AgentState) -> list[float]:
    """Validate the agent's starting state.

    Args:
        state: Current runtime state of the agent.

    Returns:
        Current location on the track.

    Raises:
        PhysicsError: If the agent is unplaced or its movement state is invalid.
    """
    location = state.location
    if location is None:
        raise PhysicsError("The agent must be placed on the track first.")
    if (
        not isfinite(state.current_speed)
        or state.current_speed < 0
        or not isfinite(state.current_heading)
        or not isfinite(state.fuel_tank_volume)
    ):
        raise PhysicsError("The agent has an invalid speed, heading or fuel volume.")
    return location


def _calculate_displacement(speed: float, heading: float) -> tuple[float, float]:
    """Calculate continuous displacement without rounding.

    Args:
        speed: Travel distance per tick.
        heading: Direction of travel in degrees.

    Returns:
        Displacement along the first and second track coordinates.
    """
    heading_radians = radians(heading)
    return speed * cos(heading_radians), speed * sin(heading_radians)


def _update_agent_state(
    agent: Car,
    location: list[float],
    displacement: tuple[float, float],
    speed: float,
    heading: float,
) -> None:
    """Apply calculated movement and fuel consumption to the agent.

    Args:
        agent: Agent to update.
        location: Starting track coordinates.
        displacement: Continuous movement along both track coordinates.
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


def apply_step(
    agent: Car,
    environment: Track,
    decision: ArrayLike,
    *,
    use_physics: bool = True,
) -> tuple[float, float]:
    """Apply one vehicle movement using signed steering and acceleration.

    Heading zero points along the positive row axis; 90 degrees points along
    the positive column axis. Positive steering turns clockwise on the image.
    In simple movement mode, steering directly changes the heading and grip
    and wheelbase constraints are disabled. Both modes use the same controls
    and retain fractional positions between ticks.

    Args:
        agent: Agent whose position, speed, heading and fuel are updated.
        environment: Track providing the surface friction coefficient.
        decision: Steering and acceleration/braking, each in [-1, 1].
        use_physics: Whether to enforce traction and bicycle-model steering.

    Returns:
        Applied continuous displacement in row-column order.

    Raises:
        PhysicsError: If the decision or starting state is invalid, or physics
            is enabled and the agent is not on a traversable pixel.
    """
    steering, acceleration = _validate_decision(decision)
    state = agent.state
    attributes = agent.attributes
    location = _validate_state(state)

    if state.fuel_tank_volume <= 0 or state.has_crashed or state.is_finished:
        return 0.0, 0.0

    traction = (
        attributes.grip_strength
        * environment.get_friction_coefficient(location)
        * _GRAVITY
        if use_physics
        else float("inf")
    )
    speed = _calculate_speed(
        state.current_speed,
        acceleration,
        attributes.top_speed,
        attributes.max_acceleration,
        attributes.max_braking,
        traction,
    )
    if use_physics:
        heading = _calculate_heading(
            state.current_heading,
            steering,
            speed,
            attributes.wheel_base,
            attributes.max_steering_angle,
            traction,
        )
    else:
        heading = (
            state.current_heading - steering * attributes.max_steering_angle
        ) % 360

    displacement = _calculate_displacement(speed, heading)
    _update_agent_state(agent, location, displacement, speed, heading)
    return displacement
