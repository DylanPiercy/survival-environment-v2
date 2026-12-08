"""Tests for genetics.genetic_algorithm.

Run with `uv run pytest tests/genetics/test_genetic_algorithm.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from agent import Car
from config import Config
from exceptions import GeneticsError
from genetics import generate_population, new_generation


def test_crossover_and_independence(ranked_population: list[Car]) -> None:
    children = new_generation(
        ranked_population, 50, 1, 0, 0, rng=np.random.default_rng(42)
    )
    assert len(children) == 4
    assert len({id(car) for car in children}) == 4
    for index, child in enumerate(children):
        assert child.state.fitness == 0
        assert child.state.location is None
        for parameters in (*child.brain.weights, *child.brain.bias):
            if index == 0:
                np.testing.assert_array_equal(parameters, 1.0)
            else:
                assert np.all(np.isin(parameters, [0.0, 1.0]))
        for parent in ranked_population:
            assert child.attributes is not parent.attributes
            assert not np.shares_memory(child.brain.weights[0], parent.brain.weights[0])
    sibling_weights = children[2].brain.weights[0].copy()
    children[1].brain.weights[0].fill(99)
    np.testing.assert_array_equal(children[2].brain.weights[0], sibling_weights)
    assert [car.state.fitness for car in ranked_population] == [0, 1, 2, 3]
    assert ranked_population[-1].state.location == [1, 2]


def test_mutation_and_elitism(ranked_population: list[Car]) -> None:
    children = new_generation(
        ranked_population, 25, 1, 0.1, 1, rng=np.random.default_rng(42)
    )
    np.testing.assert_array_equal(children[0].brain.weights[0], 1)
    for child in children[1:]:
        for parameters in (*child.brain.weights, *child.brain.bias):
            assert not np.all(parameters == 1)
        assert child.state.fuel_tank_volume == child.attributes.start_fuel_vol
    np.testing.assert_array_equal(ranked_population[-1].brain.weights[0], 1)


def test_single_agent(ranked_population: list[Car]) -> None:
    children = new_generation(ranked_population[:1], 1, 1, 1, 1)
    assert len(children) == 1
    assert children[0] is not ranked_population[0]


def test_seeded_breeding(ranked_population: list[Car]) -> None:
    first = new_generation(
        ranked_population, 100, 0.5, 0.1, 1, rng=np.random.default_rng(17)
    )
    second = new_generation(
        ranked_population, 100, 0.5, 0.1, 1, rng=np.random.default_rng(17)
    )
    for left, right in zip(first, second, strict=True):
        assert left.attributes == right.attributes
        for lhs, rhs in zip(
            left.brain.weights + left.brain.bias,
            right.brain.weights + right.brain.bias,
            strict=True,
        ):
            np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize(
    "settings", [(0, 1, 1, 1), (50, 2, 1, 1), (50, 1, -1, 1), (50, 1, 1, 2)]
)
def test_invalid_settings(
    ranked_population: list[Car],
    settings: tuple[float, float, float, float],
) -> None:
    with pytest.raises(GeneticsError):
        new_generation(ranked_population, *settings)


def test_empty_population_cannot_breed() -> None:
    with pytest.raises(GeneticsError):
        new_generation([], 50, 1, 1, 1)


def test_no_mutation_at_zero_intensity(ranked_population: list[Car]) -> None:
    children = new_generation(ranked_population, 25, 0, 0, 1)
    for child in children:
        assert child.attributes == ranked_population[-1].attributes
        np.testing.assert_array_equal(child.brain.weights[0], 1)


def test_neuron_inheritance(ranked_population: list[Car]) -> None:
    children = new_generation(
        ranked_population, 50, 1, 0, 0, rng=np.random.default_rng(42)
    )
    for child in children[1:]:
        for neuron in range(child.brain.n_hidden):
            inherited_value = child.brain.bias[0][0, neuron]
            np.testing.assert_array_equal(
                child.brain.weights[0][:, neuron], inherited_value
            )
            np.testing.assert_array_equal(
                child.brain.weights[1][neuron, :], inherited_value
            )


def test_sparse_mutation(ranked_population: list[Car]) -> None:
    children = new_generation(
        ranked_population, 25, 0, 0.1, 0.1, rng=np.random.default_rng(42)
    )
    for child in children[1:]:
        parameters = np.concatenate(
            [p.ravel() for p in child.brain.weights + child.brain.bias]
        )
        assert np.count_nonzero(parameters != 1) > 0
        assert np.count_nonzero(parameters == 1) > 0


def test_zero_mutation_rate(ranked_population: list[Car]) -> None:
    children = new_generation(
        ranked_population, 25, 0, 0.1, 0, rng=np.random.default_rng(42)
    )
    for child in children:
        assert child.attributes == ranked_population[-1].attributes
        for parameters in child.brain.weights + child.brain.bias:
            np.testing.assert_array_equal(parameters, 1)


def test_factory_preserves_network_dimensions_across_generations() -> None:
    population = generate_population(4, Config().neural_network.population_settings())
    for car in new_generation(population, 50, 1, 0.1, 1, rng=np.random.default_rng(42)):
        assert (car.brain.n_inputs, car.brain.n_outputs) == (9, 2)
        assert car.brain.weights[-1].shape == (16, 2)
