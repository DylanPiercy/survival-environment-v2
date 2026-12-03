"""Environmental observations used by agent decision-making."""

import numpy as np
from numpy.typing import NDArray

from environment.environment import Track

_MAX_SENSOR_RANGE = 200

# Preserve the legacy sensor ordering and array-axis coordinate convention.
_DIRECTIONS = (
    (-1, 0), (-1, -1), (0, -1), (1, -1),
    (1, 0), (1, 1), (0, 1), (-1, 1),
)


def _is_valid_location(environment: Track, location: list[int]) -> bool:
    """Check a position without allowing the legacy track to clamp it."""
    first_axis, second_axis = location
    first_limit, second_limit = environment.env.shape
    return (
        0 <= first_axis < first_limit
        and 0 <= second_axis < second_limit
        and bool(environment.is_location_valid(location))
    )


def get_vision_vectors(
    environment: Track, location: list[int]
) -> NDArray[np.float64]:
    """Measure normalised traversable distances along eight fixed directions.

    Args:
        environment: Track being observed.
        location: Agent position in the track's array-axis coordinates.

    Returns:
        Array of shape (1, 8) containing distances in the range [0, 1].
        Zero indicates an immediately blocked direction; one indicates
        at least 200 traversable steps. Diagonal steps retain the legacy
        counting convention.

    Raises:
        ValueError: If the starting position is not on the track.
    """
    if not _is_valid_location(environment, location):
        raise ValueError("Cannot observe the track from an invalid location.")

    distances: list[float] = []
    for first_step, second_step in _DIRECTIONS:
        first_axis, second_axis = location
        distance = 0
        while distance < _MAX_SENSOR_RANGE and _is_valid_location(
            environment, [first_axis + first_step, second_axis + second_step]
        ):
            first_axis += first_step
            second_axis += second_step
            distance += 1
        distances.append(distance / _MAX_SENSOR_RANGE)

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
