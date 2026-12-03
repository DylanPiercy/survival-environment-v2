"""Tests for simulation integration and ordered race progression."""

import unittest
from unittest.mock import patch

import numpy as np

from agent.models import AgentState
from config.models import Config, SimulationConfig, VisualisationConfig
from environment.environment import Track
from environment.models import TrackData
from genetics.genetic_algorithm import generate_population
from simulation.fitness import update_fitness
from simulation.simulation import run_simulation


def make_track() -> Track:
    """Create a small straight track with all required markers."""
    pixels = np.zeros((5, 14), dtype=np.uint8)
    pixels[1:4, 1:13] = np.arange(200, 212, dtype=np.uint8)
    return Track(TrackData(pixels=pixels))


class SimulationTests(unittest.TestCase):
    """Verify progression, termination and independent results."""

    def test_ordered_finish(self) -> None:
        track = make_track()
        state = AgentState(fuel_tank_volume=100)
        update_fitness(state, track, (2, 1), (2, 12))
        self.assertEqual(state.checkpoints_passed, list(range(1, 11)))
        self.assertTrue(state.is_finished)
        self.assertEqual(state.fitness, 11)

    def test_early_finish_not_accepted(self) -> None:
        state = AgentState(fuel_tank_volume=100)
        update_fitness(state, make_track(), (2, 10), (2, 12))
        self.assertFalse(state.is_finished)
        self.assertEqual(state.checkpoints_passed, [])

    def test_duplicate_checkpoint_not_counted(self) -> None:
        track = make_track()
        state = AgentState(fuel_tank_volume=100)
        update_fitness(state, track, (2, 1), (2, 2))
        update_fitness(state, track, (2, 2), (2, 1))
        self.assertEqual(state.checkpoints_passed, [1])

    def test_multiple_generations_both_physics_modes(self) -> None:
        for use_physics in (True, False):
            with self.subTest(use_physics=use_physics):
                config = Config(simulation=SimulationConfig(population_size=4, generations=3, max_iterations=4, use_physics=use_physics), visualisation=VisualisationConfig(show_environment=True))
                result = run_simulation(config, make_track(), show_progress=False)
                self.assertEqual(len(result.generations), 3)
                self.assertEqual(len(result.generations[0].routes), 4)
                self.assertTrue(all(1 <= item.iterations <= 4 for item in result.generations))
                self.assertEqual(result.best_agent.fitness, max(item.highest_fitness for item in result.generations))

    def test_collision_ends_generation(self) -> None:
        config = Config(simulation=SimulationConfig(population_size=1, generations=1, max_iterations=10, use_physics=False))
        population = generate_population(1, config.neural_network.population_settings())
        with patch("simulation.simulation.generate_population", return_value=population), patch.object(type(population[0]), "make_decision", return_value=np.array([100., 0., 0., 0.])):
            result = run_simulation(config, make_track(), show_progress=False)
        self.assertEqual(result.generations[0].iterations, 1)
        self.assertEqual(result.generations[0].crashed_agents, 1)
        self.assertEqual(len(result.best_agent.route), 1)


if __name__ == "__main__":
    unittest.main()
