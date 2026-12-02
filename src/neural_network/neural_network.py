from .activations import relu, sigmoid
import numpy as np


class NeuralNetwork:

    def __init__(self, n_in, n_h, n_out, activation="relu"):

        self.act = {"relu": relu, "sigmoid": sigmoid}[activation]
        self.weights, self.bias = NeuralNetwork.initialise(n_in, n_h, n_out)

    @staticmethod
    def initialise(n_in, n_h, n_out):

        w1 = np.random.randn(n_in, n_h) / np.sqrt(n_in)
        b1 = np.random.random((1, n_h))
        w2 = np.random.randn(n_h, n_out) / np.sqrt(n_h)
        b2 = np.random.random((1, n_out))
        return [w1, w2], [b1, b2]

    def __call__(self, x):
        x = x.flatten()
        x = np.dot(x, self.weights[0]) + self.bias[0]
        x = self.act(x)
        x = np.dot(x, self.weights[1]) + self.bias[1]
        return sigmoid(x)
