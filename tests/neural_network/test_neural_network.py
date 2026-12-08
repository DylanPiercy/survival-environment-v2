"""Tests for neural_network.neural_network.

Run with `uv run pytest tests/neural_network/test_neural_network.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from exceptions import NeuralNetworkError
from neural_network import FeedForwardNeuralNetwork


def test_seeded_network_initialisation_is_reproducible() -> None:
    first = FeedForwardNeuralNetwork(9, 4, 2, rng=np.random.default_rng(42))
    second = FeedForwardNeuralNetwork(9, 4, 2, rng=np.random.default_rng(42))
    for left, right in zip(
        first.weights + first.bias, second.weights + second.bias, strict=True
    ):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("activation", ["relu", "sigmoid"])
def test_zero_weights_and_biases_produce_neutral_outputs(activation: str) -> None:
    network = FeedForwardNeuralNetwork(9, 4, 2, activation)
    for parameter in network.weights + network.bias:
        parameter.fill(0)
    np.testing.assert_array_equal(network(np.ones(9)), [[0.5, 0.5]])


@pytest.mark.parametrize("sizes", [(0, 4, 2), (9, 0, 2), (9, 4, -1)])
def test_invalid_layer_sizes(sizes: tuple[int, int, int]) -> None:
    with pytest.raises(NeuralNetworkError):
        FeedForwardNeuralNetwork(*sizes)


def test_unknown_activation_is_rejected() -> None:
    with pytest.raises(NeuralNetworkError):
        FeedForwardNeuralNetwork(9, 4, 2, "unknown")


@pytest.mark.parametrize("observation", [[0], [float("nan")] * 9, [float("inf")] * 9])
def test_invalid_observations_are_rejected(observation: list[float]) -> None:
    network = FeedForwardNeuralNetwork(9, 4, 2)
    with pytest.raises(NeuralNetworkError):
        network(observation)
