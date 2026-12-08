"""Tests for simulation.fitness.

Run with `uv run pytest tests/simulation/test_fitness.py`.
"""

from __future__ import annotations

from itertools import pairwise
from math import inf

import pytest

from agent import AgentState
from environment import Track
from simulation.fitness import _progress_fields, apply_collision_penalty, update_fitness


def test_progress_follows_track_not_straight_line(
    winding_track: Track,
    agent_state: AgentState,
) -> None:
    update_fitness(agent_state, winding_track, (2, 2), (2, 3))
    early_score = agent_state.fitness
    update_fitness(agent_state, winding_track, (2, 3), (2, 12))
    assert agent_state.fitness > early_score
    assert agent_state.fitness < 1.0
    update_fitness(agent_state, winding_track, (2, 12), (2, 3))
    assert agent_state.fitness == pytest.approx(early_score)


def test_distance_field_respects_walls_and_markers(winding_track: Track) -> None:
    field, reference = _progress_fields(winding_track)[0]
    assert reference == pytest.approx(30.0)
    assert float(field[2, 2]) == 30.0
    assert float(field[5, 2]) == inf
    assert float(field[9, 2]) == inf
    assert float(field[8, 2]) == 0.0
    assert not field.flags.writeable
    assert _progress_fields(winding_track) is _progress_fields(winding_track)


def test_starting_fitness_zero(winding_track: Track, agent_state: AgentState) -> None:
    update_fitness(agent_state, winding_track, (2, 2), (2, 2))
    assert agent_state.fitness == 0.0


def test_ordered_finish(winding_track: Track, agent_state: AgentState) -> None:
    positions = [(2, 2), (2, 14), (8, 14), (8, 2), (18, 2)]
    for start, end in pairwise(positions):
        update_fitness(agent_state, winding_track, start, end)
    assert agent_state.checkpoints_passed == list(range(1, 11))
    assert agent_state.is_finished
    assert agent_state.fitness == 11.0
    apply_collision_penalty(agent_state)
    assert agent_state.fitness == 11.0


def test_early_finish_does_not_count(
    winding_track: Track,
    agent_state: AgentState,
) -> None:
    update_fitness(agent_state, winding_track, (17, 2), (18, 2))
    assert not agent_state.is_finished
    assert agent_state.fitness == 0.0


def test_penalty_preserves_checkpoints(agent_state: AgentState) -> None:
    agent_state.checkpoints_passed = [1, 2]
    agent_state.fitness = 2.7
    apply_collision_penalty(agent_state)
    assert agent_state.fitness == pytest.approx(2.6)
    agent_state.fitness = 2.03
    apply_collision_penalty(agent_state)
    assert agent_state.fitness == 2.0


def test_fractional_movement_crosses_checkpoint(
    fractional_track: Track,
    agent_state: AgentState,
) -> None:
    update_fitness(agent_state, fractional_track, (0.1, 0.4), (0.1, 1.1))
    assert agent_state.checkpoints_passed == [1]
