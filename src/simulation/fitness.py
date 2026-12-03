"""Ordered race progression and checkpoint-based fitness scoring."""

from collections.abc import Sequence

from agent import AgentState
from environment import Track, TrackPixel, euclidean_distance, euclidean_path


def update_fitness(
    state: AgentState, track: Track, start: Sequence[float], end: Sequence[float]
) -> None:
    """Record ordered checkpoint crossings and update race fitness.

    Args:
        state: Runtime state to update.
        track: Racing environment.
        start: Position before a valid movement, in row-column order.
        end: Position after the movement, in row-column order.
    """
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

    # Each checkpoint is worth one point; partial credit is bounded below one
    # so proximity can never outrank an additional completed checkpoint.
    target = track.checkpoint_centers[completed + 1]
    segment_length = track.checkpoint_distances[completed]
    distance = euclidean_distance(end, target)
    partial_credit = (
        max(0.0, min(0.99, 1.0 - distance / segment_length))
        if segment_length > 0
        else 0.0
    )
    state.fitness = completed + partial_credit
