"""Tests for neural_network.activations.

Run with `uv run pytest tests/neural_network/test_activations.py`.
"""

from __future__ import annotations

import numpy as np

from neural_network.activations import relu, sigmoid


def test_relu_clamps_negative_values() -> None:
    np.testing.assert_array_equal(relu([-2, 0, 3]), [0, 0, 3])


def test_sigmoid_is_stable_at_extreme_values() -> None:
    with np.errstate(over="raise"):
        np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
