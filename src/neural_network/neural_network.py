"""Fully connected feedforward neural network for neuro-evolution."""

from collections.abc import Callable
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from exceptions.errors import NeuralNetworkError
from neural_network.activations import relu, sigmoid

FloatArray = NDArray[np.float64]
Activation = Callable[[ArrayLike], FloatArray]

_ACTIVATIONS: dict[str, Activation] = {"relu": relu, "sigmoid": sigmoid}


class FeedForwardNeuralNetwork:
    """A fully connected neural network with one hidden layer.

    The hidden layer uses a configurable activation function, while the
    output layer uses sigmoid. Weights and biases remain mutable for genetic
    crossover and mutation.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        activation: str = "relu",
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialise the neural network.

        Args:
            input_size: Number of input neurons.
            hidden_size: Number of hidden neurons.
            output_size: Number of output neurons.
            activation: Hidden-layer activation function, either 'relu' or
                'sigmoid'.
            rng: Optional random number generator for reproducible initialisation.

        Raises:
            NeuralNetworkError: If a layer size or activation function is invalid.
        """
        self.act = self._resolve_activation(activation)
        self.weights, self.bias = self._initialise(
            input_size, hidden_size, output_size, activation=activation, rng=rng
        )
        self.n_inputs = int(input_size)
        self.n_hidden = int(hidden_size)
        self.n_outputs = int(output_size)
        self.activation = activation

    @staticmethod
    def _resolve_activation(activation_name: str) -> Activation:
        """Resolve a supported hidden-layer activation function.

        Args:
            activation_name: Name of the activation function.

        Returns:
            The corresponding activation function.

        Raises:
            NeuralNetworkError: If the activation function is unsupported.
        """
        if not isinstance(activation_name, str) or activation_name not in _ACTIVATIONS:
            supported_activations = ", ".join(_ACTIVATIONS)
            raise NeuralNetworkError(
                f"Unsupported activation {activation_name!r}. "
                f"Choose from: {supported_activations}."
            )
        return _ACTIVATIONS[activation_name]

    @staticmethod
    def _initialise(
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        activation: str = "relu",
        rng: np.random.Generator | None = None,
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        """Initialise the weights and biases for both network layers.

        ReLU weights use He normal initialisation and sigmoid weights use
        Xavier normal initialisation. All biases are initialised to zero.

        Args:
            input_size: Number of input neurons.
            hidden_size: Number of hidden neurons.
            output_size: Number of output neurons.
            activation: Hidden-layer activation function.
            rng: Optional random number generator for reproducible initialisation.

        Returns:
            A tuple containing the weight matrices and bias arrays, each
            ordered from the hidden layer to the output layer.

        Raises:
            NeuralNetworkError: If a layer size or activation function is invalid.
        """
        layer_sizes = (
            ("input_size", input_size),
            ("hidden_size", hidden_size),
            ("output_size", output_size),
        )
        for layer_name, layer_size in layer_sizes:
            if not isinstance(layer_size, Integral) or layer_size < 1:
                raise NeuralNetworkError(f"{layer_name} must be a positive integer.")

        random_generator = np.random.default_rng() if rng is None else rng

        hidden_weight_scale = (
            np.sqrt(2.0 / input_size)
            if activation == "relu"
            else np.sqrt(2.0 / (input_size + hidden_size))
        )
        output_weight_scale = np.sqrt(2.0 / (hidden_size + output_size))

        weights = [
            random_generator.normal(
                0.0, hidden_weight_scale, size=(input_size, hidden_size)
            ),
            random_generator.normal(
                0.0, output_weight_scale, size=(hidden_size, output_size)
            ),
        ]
        biases = [np.zeros((1, hidden_size)), np.zeros((1, output_size))]
        return weights, biases

    def _forward(self, inputs: ArrayLike) -> FloatArray:
        """Perform forward propagation for a single observation.

        Args:
            inputs: Array-like observation containing one value per input neuron.
                Multidimensional inputs are flattened into a single observation.

        Returns:
            The activated output values as an array of shape (1, n_outputs).

        Raises:
            NeuralNetworkError: If the observation has an incorrect number of values
                or contains non-finite values.
        """
        observation = np.asarray(inputs, dtype=np.float64).reshape(1, -1)
        if observation.size != self.n_inputs:
            raise NeuralNetworkError(
                f"Expected {self.n_inputs} input values, received {observation.size}."
            )
        if not np.all(np.isfinite(observation)):
            raise NeuralNetworkError("Input values must be finite.")

        hidden_activations = self.act(observation @ self.weights[0] + self.bias[0])
        output_values = hidden_activations @ self.weights[1] + self.bias[1]
        return sigmoid(output_values)

    def __call__(self, inputs: ArrayLike) -> FloatArray:
        """Evaluate an observation using the callable network interface.

        Args:
            inputs: Array-like observation containing one value per input neuron.

        Returns:
            The activated output values as an array of shape (1, n_outputs).

        Raises:
            NeuralNetworkError: If the observation has an incorrect number of values
                or contains non-finite values.
        """
        return self._forward(inputs)
