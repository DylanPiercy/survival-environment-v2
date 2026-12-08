"""Tests for simulation.simulation.

Run with `uv run pytest tests/simulation/test_simulation.py`.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from agent.agent import Car
from agent.models import AgentState
from config.models import Config, SimulationConfig
from environment.environment import Track
from environment.models import TrackData
from genetics.genetic_algorithm import generate_population
from simulation.fitness import update_fitness
from simulation.simulation import (
    _check_stationary,
    _record_generation,
    _run_generation,
    _step_agent,
    run_simulation,
)


def test_collision_penalty_integrated(winding_track: Track) -> None:
    agent = generate_population(1, {"n_h": 4, "activation": "relu"})[0]
    agent.update_coordinates((2, 12))
    agent.state.current_heading = 0.0
    agent.state.current_speed = 2.0
    update_fitness(agent.state, winding_track, (2, 12), (2, 12))
    before = agent.state.fitness
    assert before > 0.1
    with patch.object(type(agent), "make_decision", return_value=(0.0, 0.0)):
        _step_agent(agent, winding_track, SimulationConfig(use_physics=False), 0)
    assert agent.state.has_crashed
    assert agent.state.fitness == pytest.approx(before - 0.1)
    assert agent.state.location == [2.0, 12.0]


def test_stationary_agent_stops_at_threshold(
    agent_state: AgentState,
    stationary_settings: SimulationConfig,
) -> None:
    agent_state.fitness = 0.75
    for _ in range(4):
        _check_stationary(agent_state, (2.0, 2.0), (2.0, 2.0), stationary_settings)
    assert not agent_state.is_stationary
    _check_stationary(agent_state, (2.0, 2.0), (2.0, 2.0), stationary_settings)
    assert agent_state.is_stationary
    assert not agent_state.has_crashed
    assert agent_state.fitness == 0.75


def test_subpixel_movement_accumulates(
    agent_state: AgentState,
    stationary_settings: SimulationConfig,
) -> None:
    for step in range(20):
        _check_stationary(
            agent_state, (0.0, step * 0.3), (0.0, (step + 1) * 0.3), stationary_settings
        )
    assert not agent_state.is_stationary
    assert agent_state.stationary_iterations < 5


def test_movement_resets_count(
    agent_state: AgentState,
    stationary_settings: SimulationConfig,
) -> None:
    for _ in range(4):
        _check_stationary(agent_state, (2.0, 2.0), (2.0, 2.0), stationary_settings)
    _check_stationary(agent_state, (2.0, 2.0), (2.0, 3.0), stationary_settings)
    assert agent_state.stationary_iterations == 0
    assert agent_state.stationary_anchor == (2.0, 3.0)


def test_disabled_detection(agent_state: AgentState) -> None:
    settings = SimulationConfig(stationary_iterations=0)
    for _ in range(200):
        _check_stationary(agent_state, (2.0, 2.0), (2.0, 2.0), settings)
    assert not agent_state.is_stationary


def test_generation_ends_and_records_stationary_agents(
    stationary_settings: SimulationConfig,
) -> None:
    pixels = np.full((5, 20), 255, dtype=np.uint8)
    pixels[2, 2:14] = np.arange(200, 212, dtype=np.uint8)
    track = Track(TrackData(pixels=pixels))
    population = generate_population(2, {"n_h": 4, "activation": "relu"})
    for agent in population:
        agent.update_coordinates((2.0, 2.0))
        agent.state.current_speed = 0.0
    with patch.object(type(population[0]), "make_decision", return_value=(0.0, 0.0)):
        iterations = _run_generation(population, track, stationary_settings, 1, False)
    assert iterations == 5
    result = _record_generation(population, 1, iterations, 0.0, retain_routes=False)
    assert result.stationary_agents == 2
    assert result.crashed_agents == 0
    assert result.finished_agents == 0
    population[0].reset()
    assert not population[0].state.is_stationary
    assert population[0].state.stationary_iterations == 0
    assert population[0].state.stationary_anchor is None


@pytest.mark.integration
@pytest.mark.parametrize("use_physics", [True, False])
@pytest.mark.parametrize("use_nn", [True, False])
def test_simulation_completes_in_all_modes(use_physics: bool, use_nn: bool) -> None:
    pixels = np.zeros((9, 24), dtype=np.uint8)
    pixels[1:8, 1:23] = 255
    for index, marker in enumerate(range(200, 212)):
        pixels[1:8, 1 + index] = marker
    track = Track(TrackData(pixels=pixels))
    config = Config(
        simulation=SimulationConfig(
            population_size=8,
            generations=3,
            max_iterations=12,
            use_physics=use_physics,
            use_neural_network=use_nn,
        )
    )
    result = run_simulation(config, track, show_progress=False)
    assert len(result.generations) == 3
    if use_nn:
        fitness = [item.highest_fitness for item in result.generations]
        assert fitness == sorted(fitness)


def test_generation_snapshot_preserves_fractional_route(fractional_car: Car) -> None:
    fractional_car.update_coordinates([5.2, 5.3])
    result = _record_generation([fractional_car], 1, 1, 0.0, retain_routes=True)
    fractional_car.reset()
    assert result.best_agent.route[-1] == (5.2, 5.3)
    assert result.routes[0][-1] == (5.2, 5.3)
