"""Numerically stable neural network activation functions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def relu(inputs: ArrayLike) -> NDArray[np.float64]:
    """Apply the rectified linear unit (ReLU) activation function.

    Args:
        inputs: Scalar or array-like values to activate.

    Returns:
        An array where negative values are replaced with zero and
        non-negative values remain unchanged.
    """
    return np.maximum(0.0, np.asarray(inputs, dtype=np.float64))


def sigmoid(inputs: ArrayLike) -> NDArray[np.float64]:
    """Apply the sigmoid activation function element-wise.

    Args:
        inputs: Scalar or array-like values to activate.

    Returns:
        An array of activated values between zero and one.
    """
    values = np.asarray(inputs, dtype=np.float64)
    exponential = np.exp(-np.abs(values))

    return np.where(
        values >= 0,
        1.0 / (1.0 + exponential),
        exponential / (1.0 + exponential),
    )
