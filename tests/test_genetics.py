"""Regression tests for independent genetic evolution."""

import unittest

import numpy as np

from genetics.genetic_algorithm import generate_population, new_generation


class GeneticsTests(unittest.TestCase):
    """Verify selection, inheritance, mutation and population integrity."""

    def setUp(self) -> None:
        self.population = generate_population(
            4, {"n_in": 8, "n_h": 16, "n_out": 4, "activation": "relu"}
        )
        for index, car in enumerate(self.population):
            car.state.fitness = float(index)
            car.state.location = [1, 2]
            for parameters in (*car.brain.weights, *car.brain.bias):
                parameters.fill(index - 2.0)

    def test_crossover_and_independence(self) -> None:
        children = new_generation(self.population, 50, 1, 0, 0,
                                  rng=np.random.default_rng(42))
        self.assertEqual(len(children), 4)
        self.assertEqual(len({id(car) for car in children}), 4)
        for index, child in enumerate(children):
            self.assertEqual(child.state.fitness, 0)
            self.assertIsNone(child.state.location)
            for parameters in (*child.brain.weights, *child.brain.bias):
                np.testing.assert_array_equal(parameters, 1.0 if index == 0 else 0.5)
            for parent in self.population:
                self.assertIsNot(child.attributes, parent.attributes)
                self.assertFalse(np.shares_memory(child.brain.weights[0], parent.brain.weights[0]))
        children[1].brain.weights[0].fill(99)
        np.testing.assert_array_equal(children[2].brain.weights[0], 0.5)
        self.assertEqual([car.state.fitness for car in self.population], [0, 1, 2, 3])
        self.assertEqual(self.population[-1].state.location, [1, 2])

    def test_mutation_and_elitism(self) -> None:
        children = new_generation(self.population, 25, 1, 0.1, 1,
                                  rng=np.random.default_rng(42))
        np.testing.assert_array_equal(children[0].brain.weights[0], 1)
        for child in children[1:]:
            for parameters in (*child.brain.weights, *child.brain.bias):
                self.assertFalse(np.all(parameters == 1))
            self.assertEqual(child.state.fuel_tank_volume, child.attributes.start_fuel_vol)
        np.testing.assert_array_equal(self.population[-1].brain.weights[0], 1)

    def test_single_agent(self) -> None:
        children = new_generation(self.population[:1], 1, 1, 1, 1)
        self.assertEqual(len(children), 1)
        self.assertIsNot(children[0], self.population[0])

    def test_seeded_breeding(self) -> None:
        first = new_generation(self.population, 100, 0.5, 0.1, 1,
                               rng=np.random.default_rng(17))
        second = new_generation(self.population, 100, 0.5, 0.1, 1,
                                rng=np.random.default_rng(17))
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left.attributes, right.attributes)
            for lhs, rhs in zip(left.brain.weights + left.brain.bias,
                                right.brain.weights + right.brain.bias, strict=True):
                np.testing.assert_array_equal(lhs, rhs)

    def test_invalid_settings(self) -> None:
        for settings in ((0, 1, 1, 1), (50, 2, 1, 1), (50, 1, -1, 1), (50, 1, 1, 2)):
            with self.assertRaises(ValueError):
                new_generation(self.population, *settings)
        with self.assertRaises(ValueError):
            new_generation([], 50, 1, 1, 1)

    def test_no_mutation_at_zero_intensity(self) -> None:
        children = new_generation(self.population, 25, 0, 0, 1)
        for child in children:
            self.assertEqual(child.attributes, self.population[-1].attributes)
            np.testing.assert_array_equal(child.brain.weights[0], 1)
