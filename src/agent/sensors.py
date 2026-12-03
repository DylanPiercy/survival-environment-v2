"""Environmental observations used by agent decision-making."""

from math import cos, inf, isclose, isfinite, radians, sin

import numpy as np
from numpy.typing import NDArray

from environment.environment import Track

_MAX_SENSOR_RANGE = 200
# Heading increases counterclockwise in the row-column convention.
_SENSOR_OFFSETS = (0, -45, -90, -135, -180, -225, -270, -315)


def _is_valid_location(environment: Track, location: list[int]) -> bool:
    """Return whether a pixel is within the traversable track.

    Args:
        environment: Track being observed.
        location: Pixel in row-column order.

    Returns:
        Whether the pixel is traversable.
    """
    row, column = location
    return (
        0 <= row < environment.height
        and 0 <= column < environment.width
        and environment.is_location_valid(location)
    )


def _axis_traversal(component: float) -> tuple[int, float, float]:
    """Calculate grid traversal parameters for one ray axis.

    Args:
        component: Row or column component of the unit ray direction.

    Returns:
        Pixel step, distance to the first cell boundary, and distance
        between subsequent boundaries along this axis.
    """
    if abs(component) < 1e-12:
        return 0, inf, inf
    interval = 1.0 / abs(component)
    return (1 if component > 0 else -1), interval / 2.0, interval


def _measure_distance(
    environment: Track, location: list[int], heading: float
) -> float:
    """Measure distance from a pixel centre to the first blocked cell.

    Args:
        environment: Track being observed.
        location: Starting pixel in row-column order.
        heading: Ray direction in degrees using the physics convention.

    Returns:
        Euclidean distance in pixels, capped at the maximum sensor range.
    """
    angle = radians(heading % 360.0)
    row_step, row_boundary, row_interval = _axis_traversal(cos(angle))
    column_step, column_boundary, column_interval = _axis_traversal(sin(angle))
    row, column = location

    while True:
        distance = min(row_boundary, column_boundary)
        if distance >= _MAX_SENSOR_RANGE:
            return float(_MAX_SENSOR_RANGE)

        if isclose(row_boundary, column_boundary, rel_tol=1e-12, abs_tol=1e-12):
            # A corner crossing must not see through diagonally touching walls.
            if not _is_valid_location(environment, [row + row_step, column]) or not (
                _is_valid_location(environment, [row, column + column_step])
            ):
                return distance
            row += row_step
            column += column_step
            row_boundary += row_interval
            column_boundary += column_interval
        elif row_boundary < column_boundary:
            row += row_step
            row_boundary += row_interval
        else:
            column += column_step
            column_boundary += column_interval

        if not _is_valid_location(environment, [row, column]):
            return distance


def get_vision_vectors(
    environment: Track, location: list[int], heading: float
) -> NDArray[np.float64]:
    """Measure normalised distances along eight vehicle-relative rays.

    Args:
        environment: Track being observed.
        location: Agent position in row-column order.
        heading: Vehicle heading in degrees (zero is positive row; 90 is
            positive column), matching the physics engine.

    Returns:
        Array of shape (1, 8), ordered front, front-right, right,
        rear-right, rear, rear-left, left and front-left. Distances are
        measured in pixels and normalised to the range [0, 1].

    Raises:
        ValueError: If the starting position or heading is invalid.
    """
    if not _is_valid_location(environment, location):
        raise ValueError("Cannot observe the track from an invalid location.")
    if not isfinite(heading):
        raise ValueError("Sensor heading must be finite.")

    distances = [
        _measure_distance(environment, location, heading + offset) / _MAX_SENSOR_RANGE
        for offset in _SENSOR_OFFSETS
    ]
    return np.asarray(distances, dtype=np.float64).reshape(1, -1)


def get_nearby_locations(
    environment: Track,
    location: list[int],
    view_range: tuple[int, int, int, int],
    *,
    initial_step: bool = False,
) -> list[list[int]]:
    """Find valid destinations for the legacy random movement policy.

    Args:
        environment: Track being observed.
        location: Current agent position.
        view_range: Movement limits ordered left, right, up and down.
        initial_step: Whether to restrict movement to the initial upward region.

    Returns:
        Valid destinations, excluding the current position.
    """
    left, right, up, down = view_range
    first_axis, second_axis = location
    return [
        [first, second]
        for second in range(second_axis - up, second_axis + (0 if initial_step else down) + 1)
        for first in range(first_axis - left, first_axis + right + 1)
        if [first, second] != location
        and _is_valid_location(environment, [first, second])
    ]
