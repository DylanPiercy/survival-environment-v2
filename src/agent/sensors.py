"""Environmental observations used by agent decision-making."""

from collections import OrderedDict
from collections.abc import Sequence
from math import cos, floor, inf, isfinite, radians, sin
from weakref import WeakKeyDictionary

import numpy as np
from numba import njit
from numpy.typing import NDArray

from environment import Track, pixel_coordinates
from exceptions.errors import SensorError

_MAX_SENSOR_RANGE = 200
_MAX_CACHE_ENTRIES = 16_384

# Track data is immutable. Weak keys allow unused tracks and caches to expire.
type _SensorPose = tuple[float, float, float]
type _SensorReadings = tuple[float, ...]
_sensor_caches: WeakKeyDictionary[Track, OrderedDict[_SensorPose, _SensorReadings]] = (
    WeakKeyDictionary()
)
# Heading increases counterclockwise in the row-column convention.
_SENSOR_OFFSETS = (0, -45, -90, -135, -180, -225, -270, -315)


def _is_valid_location(environment: Track, location: Sequence[float]) -> bool:
    """Return whether a pixel is within the traversable track.

    Args:
        environment: Track being observed.
        location: Pixel in row-column order.

    Returns:
        Whether the pixel is traversable.
    """
    return environment.is_location_valid(location)


@njit(cache=True)
def _axis_traversal(
    position: float, pixel: int, component: float
) -> tuple[int, float, float]:
    """Calculate grid traversal parameters for one ray axis.

    Args:
        position: Continuous coordinate of the ray origin.
        pixel: Index of the starting cell.
        component: Row or column component of the unit ray direction.

    Returns:
        Pixel step, distance to the first cell boundary, and distance
        between subsequent boundaries along this axis.
    """
    if abs(component) < 1e-12:
        return 0, inf, inf
    interval = 1.0 / abs(component)
    step = 1 if component > 0 else -1
    boundary = pixel + step * 0.5
    return step, max(0.0, (boundary - position) / component), interval


@njit(cache=True)
def _is_traversable_pixel(pixels: NDArray[np.uint8], row: int, column: int) -> bool:
    """Check a grid cell without allocating a Python coordinate or Track object."""
    return (
        0 <= row < pixels.shape[0]
        and 0 <= column < pixels.shape[1]
        and pixels[row, column] != 0
    )


@njit(cache=True)
def _measure_distance_kernel(
    pixels: NDArray[np.uint8],
    row_position: float,
    column_position: float,
    heading: float,
    maximum_range: int,
) -> float:
    """Trace a continuous ray through the grid using compiled numeric loops.

    Args:
        pixels: Read-only track grid in row-column order.
        row_position: Continuous row coordinate of the ray origin.
        column_position: Continuous column coordinate of the ray origin.
        heading: Ray direction in degrees.
        maximum_range: Maximum distance in pixels.

    Returns:
        Distance to the first blocked pixel, capped at maximum range.
    """
    angle = radians(heading % 360.0)
    row = floor(row_position + 0.5)
    column = floor(column_position + 0.5)
    row_step, row_boundary, row_interval = _axis_traversal(
        row_position, row, cos(angle)
    )
    column_step, column_boundary, column_interval = _axis_traversal(
        column_position, column, sin(angle)
    )

    while True:
        distance = min(row_boundary, column_boundary)
        if distance >= maximum_range:
            return float(maximum_range)

        # Equivalent to math.isclose for finite values; avoid inf comparisons
        # treating axis-aligned rays as corner crossings.
        corner = (
            isfinite(row_boundary)
            and isfinite(column_boundary)
            and abs(row_boundary - column_boundary)
            <= max(1e-12, 1e-12 * max(abs(row_boundary), abs(column_boundary)))
        )
        if corner:
            if not _is_traversable_pixel(pixels, row + row_step, column) or not (
                _is_traversable_pixel(pixels, row, column + column_step)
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

        if not _is_traversable_pixel(pixels, row, column):
            return distance


def _measure_distance(
    environment: Track, location: Sequence[float], heading: float
) -> float:
    """Measure a ray using the compiled grid traversal kernel.

    Args:
        environment: Track being observed.
        location: Continuous starting position in row-column order.
        heading: Ray direction in degrees using the physics convention.

    Returns:
        Euclidean distance in pixels, capped at the maximum sensor range.
    """
    return float(
        _measure_distance_kernel(
            environment.env,
            float(location[0]),
            float(location[1]),
            float(heading),
            _MAX_SENSOR_RANGE,
        )
    )


def _get_cached_readings(
    environment: Track, location: Sequence[float], heading: float
) -> _SensorReadings:
    """Retrieve or calculate sensor readings for an exact vehicle pose.

    Args:
        environment: Immutable track being observed.
        location: Valid continuous row-column position.
        heading: Finite vehicle heading in degrees.

    Returns:
        Immutable normalised sensor readings in vehicle-relative order.
    """
    pose = (float(location[0]), float(location[1]), float(heading))
    cache = _sensor_caches.get(environment)
    if cache is None:
        cache = OrderedDict()
        _sensor_caches[environment] = cache

    readings = cache.get(pose)
    if readings is not None:
        cache.move_to_end(pose)
        return readings

    readings = tuple(
        _measure_distance(environment, pose[:2], pose[2] + offset) / _MAX_SENSOR_RANGE
        for offset in _SENSOR_OFFSETS
    )
    cache[pose] = readings
    if len(cache) > _MAX_CACHE_ENTRIES:
        _ = cache.popitem(last=False)
    return readings


def get_vision_vectors(
    environment: Track, location: Sequence[float], heading: float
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
        SensorError: If the starting position or heading is invalid.
    """
    if not _is_valid_location(environment, location):
        raise SensorError("Cannot observe the track from an invalid location.")
    if not isfinite(heading):
        raise SensorError("Sensor heading must be finite.")

    distances = _get_cached_readings(environment, location, heading)
    return np.asarray(distances, dtype=np.float64).reshape(1, -1)


def get_nearby_locations(
    environment: Track,
    location: Sequence[float],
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
    first_axis, second_axis = pixel_coordinates(location)
    return [
        [first, second]
        for second in range(
            second_axis - up, second_axis + (0 if initial_step else down) + 1
        )
        for first in range(first_axis - left, first_axis + right + 1)
        if (first, second) != (first_axis, second_axis)
        and _is_valid_location(environment, [first, second])
    ]
