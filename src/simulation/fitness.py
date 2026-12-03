"""Score ordered race progression using traversable track distances."""

from collections.abc import Sequence
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import inf, isfinite, sqrt
from typing import cast

import numpy as np
from numba import njit
from numpy.typing import NDArray

from agent import AgentState
from environment import Track, TrackPixel, euclidean_path, pixel_coordinates

_MAX_PARTIAL_CREDIT = 0.99
_COLLISION_PENALTY = 0.1
_DIAGONAL_COST = sqrt(2.0)


@njit(cache=True)
def _shortest_distances(
    allowed: NDArray[np.bool_],
    target_indices: NDArray[np.intp],
    stride: int,
) -> NDArray[np.float64]:
    """Calculate shortest distances using a compiled multi-source Dijkstra search.

    Args:
        allowed: Flattened traversable grid padded by a one-pixel wall.
        target_indices: Sorted flattened indices of the destination marker.
        stride: Width of the padded grid.

    Returns:
        Flattened float64 distance field, including the padded boundary.
    """
    distances = np.full(allowed.size, inf, dtype=np.float64)
    frontier = [(0.0, int(index)) for index in target_indices]
    heapify(frontier)
    for index in target_indices:
        distances[index] = 0.0

    cardinal_offsets = (-stride, stride, -1, 1)
    diagonal_offsets = ((-stride, -1), (-stride, 1), (stride, -1), (stride, 1))
    while frontier:
        distance, index = heappop(frontier)
        if distance > distances[index]:
            continue
        for offset in cardinal_offsets:
            neighbour = index + offset
            candidate = distance + 1.0
            if allowed[neighbour] and candidate < distances[neighbour]:
                distances[neighbour] = candidate
                heappush(frontier, (candidate, neighbour))
        for row_offset, column_offset in diagonal_offsets:
            neighbour = index + row_offset + column_offset
            candidate = distance + _DIAGONAL_COST
            # Match the environment's conservative diagonal collision rule.
            if (
                allowed[index + row_offset]
                and allowed[index + column_offset]
                and allowed[neighbour]
                and candidate < distances[neighbour]
            ):
                distances[neighbour] = candidate
                heappush(frontier, (candidate, neighbour))
    return distances


def _distance_field(
    track: Track, previous_marker: int, target_marker: int
) -> NDArray[np.float32]:
    """Calculate shortest traversable distances to the next marker.

    Args:
        track: Racing environment.
        previous_marker: Pixel code of the preceding race marker.
        target_marker: Pixel code of the next required race marker.

    Returns:
        Grid of distances in pixels; unreachable cells contain infinity.
    """
    pixels = track.env
    markers = (pixels >= TrackPixel.START) & (pixels <= TrackPixel.FINISH)
    traversable = (pixels != TrackPixel.OUT_OF_BOUNDS) & (
        ~markers | (pixels == previous_marker) | (pixels == target_marker)
    )
    # Pad with walls to simplify neighbour checks at image boundaries.
    stride = track.width + 2
    allowed = np.pad(traversable, 1, constant_values=False).ravel()
    target_indices = np.flatnonzero(
        np.pad(pixels == target_marker, 1, constant_values=False).ravel()
    )
    distances = _shortest_distances(allowed, target_indices, stride)
    field = (
        np.asarray(distances, dtype=np.float32)
        .reshape(track.height + 2, stride)[1:-1, 1:-1]
        .copy()
    )
    field.setflags(write=False)
    return field


@lru_cache(maxsize=1)
def _progress_fields(track: Track) -> tuple[tuple[NDArray[np.float32], float], ...]:
    """Cache distance fields and reference distances for one immutable track.

    Args:
        track: Racing environment shared by the population.

    Returns:
        One distance field and reference distance for each race segment.
    """
    fields: list[tuple[NDArray[np.float32], float]] = []
    for previous_marker in range(int(TrackPixel.START), int(TrackPixel.FINISH)):
        field = _distance_field(track, previous_marker, previous_marker + 1)
        reference = min(
            (
                distance
                for row, column in track.get_value_locations(previous_marker)
                if isfinite(distance := float(cast(np.float32, field[row, column])))
            ),
            default=inf,
        )
        fields.append((field, reference))
    return tuple(fields)


def _partial_credit(track: Track, completed: int, location: Sequence[float]) -> float:
    """Calculate bounded progress towards the next required marker.

    Args:
        track: Racing environment.
        completed: Number of checkpoints already passed.
        location: Current continuous row-column position.

    Returns:
        Partial fitness in [0, 0.99], or zero for unreachable positions.
    """
    field, reference = _progress_fields(track)[completed]
    row, column = pixel_coordinates(location)
    if not (0 <= row < track.height and 0 <= column < track.width):
        return 0.0
    distance = float(cast(np.float32, field[row, column]))
    if not isfinite(reference) or not isfinite(distance) or reference <= 0:
        return 0.0
    return max(0.0, min(_MAX_PARTIAL_CREDIT, 1.0 - distance / reference))


def update_fitness(
    state: AgentState, track: Track, start: Sequence[float], end: Sequence[float]
) -> None:
    """Record sequential checkpoint crossings and update race fitness.

    Args:
        state: Runtime state to update.
        track: Racing environment.
        start: Position before a valid movement, in row-column order.
        end: Position after the movement, in row-column order.
    """
    if state.is_finished or state.has_crashed:
        return

    checkpoint_count = len(track.checkpoints)
    for pixel in euclidean_path(start, end):
        value = track.get_pixel_value(pixel)
        next_checkpoint = len(state.checkpoints_passed) + 1
        if next_checkpoint <= checkpoint_count:
            if value == int(TrackPixel.START) + next_checkpoint:
                state.checkpoints_passed.append(next_checkpoint)
        elif value == TrackPixel.FINISH:
            state.is_finished = True
            break

    completed = len(state.checkpoints_passed)
    if state.is_finished:
        state.fitness = float(checkpoint_count + 1)
        return

    state.fitness = completed + _partial_credit(track, completed, end)


def apply_collision_penalty(state: AgentState) -> None:
    """Reduce partial fitness after a collision without losing checkpoints.

    Args:
        state: Runtime state of an agent that has collided with a wall.
    """
    if not state.is_finished:
        state.fitness = max(
            float(len(state.checkpoints_passed)), state.fitness - _COLLISION_PENALTY
        )
