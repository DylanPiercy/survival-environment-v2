"""Validate race marker geometry and ordered track connectivity."""

from collections import deque
from collections.abc import Sequence
from itertools import pairwise
from typing import cast

import numpy as np
from numpy.typing import NDArray

from exceptions.errors import TrackValidationError


def validate_marker_connectivity(
    pixels: NDArray[np.uint8], marker_values: Sequence[int]
) -> None:
    """Ensure markers are contiguous and successive race segments are reachable.

    Args:
        pixels: Validated two-dimensional track pixel grid.
        marker_values: Required marker codes in race order.

    Raises:
        TrackValidationError: If a marker is disconnected or a segment is unreachable.
    """
    stride = pixels.shape[1] + 2
    padded = np.pad(pixels, 1, constant_values=0)
    values = cast(list[int], padded.ravel().tolist())
    marker_indices = {
        marker: set(map(int, np.flatnonzero(padded.ravel() == marker)))
        for marker in marker_values
    }
    cardinal_offsets = (-stride, stride, -1, 1)
    # A painted diagonal line is a valid single marker.
    marker_offsets = (*cardinal_offsets, -stride - 1, -stride + 1,
                      stride - 1, stride + 1)
    for marker, indices in marker_indices.items():
        if not indices:
            raise TrackValidationError(f"Missing track marker {marker}.")
        if not _marker_is_connected(indices, marker_offsets):
            raise TrackValidationError(
                f"Track marker {marker} is disconnected; paint exactly one "
                "contiguous region for each marker."
            )

    marker_codes = set(marker_values)
    for previous, target in pairwise(marker_values):
        allowed = [
            value != 0 and (value not in marker_codes or value in (previous, target))
            for value in values
        ]
        if not _segment_is_connected(
            allowed, marker_indices[previous], marker_indices[target], cardinal_offsets
        ):
            raise TrackValidationError(
                f"Track segment {previous} -> {target} is disconnected; "
                "all marker pixels must be reachable without crossing walls "
                "or unrelated race markers."
            )


def _marker_is_connected(indices: set[int], offsets: tuple[int, ...]) -> bool:
    """Check whether a marker forms a single eight-connected region.

    Args:
        indices: Flattened indices of marker pixels in a padded grid.
        offsets: Neighbour offsets, including diagonal neighbours.

    Returns:
        Whether all marker pixels belong to one region.
    """
    remaining = indices.copy()
    frontier = deque([remaining.pop()])
    while frontier and remaining:
        index = frontier.popleft()
        for offset in offsets:
            neighbour = index + offset
            if neighbour in remaining:
                remaining.remove(neighbour)
                frontier.append(neighbour)
    return not remaining


def _segment_is_connected(
    allowed: list[bool],
    previous_indices: set[int],
    target_indices: set[int],
    offsets: tuple[int, ...],
) -> bool:
    """Check reachability of both markers through an allowed segment.

    Args:
        allowed: Padded grid of traversable cells; modified in place as visited.
        previous_indices: Pixels of the preceding marker.
        target_indices: Pixels of the next marker.
        offsets: Cardinal neighbour offsets, preventing diagonal corner cutting.

    Returns:
        Whether every pixel of both markers is reachable from one source pixel.
    """
    remaining = previous_indices | target_indices
    start = min(previous_indices)
    remaining.remove(start)
    allowed[start] = False
    frontier = deque([start])
    while frontier and remaining:
        index = frontier.popleft()
        for offset in offsets:
            neighbour = index + offset
            if allowed[neighbour]:
                allowed[neighbour] = False
                remaining.discard(neighbour)
                frontier.append(neighbour)
    return not remaining
