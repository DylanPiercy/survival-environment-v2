"""Population selection, crossover and mutation for racing agents."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from math import isfinite
from typing import cast

import numpy as np
from numpy.typing import NDArray

from agent import AgentAttributes, Car, create_random_car
from exceptions.errors import GeneticsError
from neural_network import FeedForwardNeuralNetwork


def generate_population(size: int, config: Mapping[str, int | str]) -> list[Car]:
    """Create an initial population of independent random agents.

    Args:
        size: Number of agents to create.
        config: Neural network settings accepted by the agent factory.

    Returns:
        Newly initialised agents.

    Raises:
        GeneticsError: If the population size is not positive.
    """
    if size < 1:
        raise GeneticsError("Population size must be positive.")
    return [create_random_car(config) for _ in range(size)]


def _clone(parent: Car) -> Car:
    """Copy inherited characteristics and brain into a fresh agent.

    Args:
        parent: Agent whose inherited characteristics are copied.

    Returns:
        Independent agent with reset runtime state.
    """
    return Car(parent.attributes, deepcopy(parent.brain))


def _crossover_brains(
    first_brain: FeedForwardNeuralNetwork,
    second_brain: FeedForwardNeuralNetwork,
    rng: np.random.Generator,
) -> FeedForwardNeuralNetwork:
    """Inherit complete hidden neurons from compatible networks.

    Args:
        first_brain: First parent network.
        second_brain: Second parent network.
        rng: Random generator used for neuron inheritance.

    Returns:
        Independent network containing inherited parameters.

    Raises:
        GeneticsError: If network architectures or activation functions differ.
    """
    first_signature = (
        first_brain.n_inputs,
        first_brain.n_hidden,
        first_brain.n_outputs,
        first_brain.activation,
    )
    second_signature = (
        second_brain.n_inputs,
        second_brain.n_hidden,
        second_brain.n_outputs,
        second_brain.activation,
    )
    if first_signature != second_signature:
        raise GeneticsError("Parent neural network architectures must match.")

    brain = deepcopy(first_brain)
    # Keep each hidden neuron's incoming weights, bias and outgoing weights together.
    inherit_first = rng.random(first_brain.n_hidden) < 0.5
    brain.weights = [
        np.where(
            inherit_first[None, :], first_brain.weights[0], second_brain.weights[0]
        ),
        np.where(
            inherit_first[:, None], first_brain.weights[1], second_brain.weights[1]
        ),
    ]
    brain.bias = [
        np.where(inherit_first[None, :], first_brain.bias[0], second_brain.bias[0]),
        np.where(
            rng.random(first_brain.bias[1].shape) < 0.5,
            first_brain.bias[1],
            second_brain.bias[1],
        ),
    ]
    return brain


def _crossover(first_parent: Car, second_parent: Car, rng: np.random.Generator) -> Car:
    """Combine physical characteristics and inherit complete hidden neurons.

    Args:
        first_parent: First selected agent.
        second_parent: Second selected agent.
        rng: Random generator used for inheritance.

    Returns:
        Independent child with a fresh runtime state.
    """
    inherited_attributes = {
        field: getattr(
            (first_parent if rng.random() < 0.5 else second_parent).attributes,
            field,
        )
        for field in AgentAttributes.model_fields
    }
    attributes = AgentAttributes.model_validate(inherited_attributes)
    brain = _crossover_brains(first_parent.brain, second_parent.brain, rng)
    return Car(attributes, brain)


def _mutate(car: Car, intensity: float, rate: float, rng: np.random.Generator) -> None:
    """Mutate an independent offspring's physical and neural characteristics.

    Args:
        car: Offspring to mutate in place.
        intensity: Scale of the mutation noise.
        rate: Independent mutation probability for each eligible parameter.
        rng: Random generator used for mutation.
    """
    attributes = car.attributes.model_dump()
    # Preserve the legacy physical mutation ranges and bounds at intensity 1.
    mutation_ranges = {
        "mass": (100.0, 1.0, 5000.0),
        "top_speed": (10.0, 1.0, 300.0),
        "max_acceleration": (5.0, 1.0, 20.0),
        "max_braking": (0.25, 0.00001, 1.0),
        "grip_strength": (0.25, 0.00001, 1.0),
        "max_steering_angle": (5.0, 1.0, 90.0),
    }
    for field, (variation, minimum, maximum) in mutation_ranges.items():
        if rng.random() >= rate:
            continue
        current_value = cast(float, attributes[field])
        change = rng.uniform(-variation, variation) * intensity

        attributes[field] = min(max(current_value + change, minimum), maximum)

    if rng.random() < rate:
        fuel_scale = max(0.01, 1.0 + rng.uniform(-0.25, 0.25) * intensity)
        fuel_volume = cast(float, attributes["start_fuel_vol"])
        attributes["start_fuel_vol"] = fuel_volume * fuel_scale
    car.attributes = AgentAttributes.model_validate(attributes)

    # Zero-centred noise preserves signed weights and allows zero biases to evolve.
    for parameters in (*car.brain.weights, *car.brain.bias):
        mutation_mask = rng.random(parameters.shape) < rate
        noise = rng.normal(0.0, intensity, size=parameters.shape)
        parameters += np.where(mutation_mask, noise, 0.0)

    car.reset()


def new_generation(
    population: Sequence[Car],
    keep_percentage: float,
    crossover_rate: float,
    mutation_intensity: float,
    mutation_rate: float,
    *,
    rng: np.random.Generator | None = None,
) -> list[Car]:
    """Breed a new population without modifying the previous generation.

    The highest-performing agent is copied unchanged (elitism). Remaining
    agents are bred from the selected parent pool or cloned, then optionally
    mutated parameter by parameter. All agents start with fresh runtime state.

    Args:
        population: Evaluated agents from the previous generation.
        keep_percentage: Percentage of highest-fitness agents eligible to breed.
        crossover_rate: Probability of crossover for each offspring.
        mutation_intensity: Standard deviation of additive neural parameter noise
            and multiplier for the legacy physical mutation ranges.
        mutation_rate: Independent mutation probability per neural parameter
            and eligible physical attribute of each non-elite offspring.
        rng: Optional random generator for reproducible breeding.

    Returns:
        An independent population of the same size.

    Raises:
        GeneticsError: If the population, fitness scores or settings are invalid,
            or the selected parents have incompatible network architectures.
    """
    if not population:
        raise GeneticsError("Population must not be empty.")
    if not 0 < keep_percentage <= 100:
        raise GeneticsError("Keep percentage must be in (0, 100).")
    if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
        raise GeneticsError("Crossover and mutation rates must be in [0, 1].")
    if not isfinite(mutation_intensity) or mutation_intensity < 0:
        raise GeneticsError("Mutation intensity must be finite and non-negative.")
    if any(not isfinite(car.state.fitness) for car in population):
        raise GeneticsError("All fitness scores must be finite.")

    rng = np.random.default_rng() if rng is None else rng
    parent_count = max(1, int(len(population) * keep_percentage / 100))
    parents = sorted(population, key=lambda car: car.state.fitness, reverse=True)[
        :parent_count
    ]
    offspring = [_clone(parents[0])]

    while len(offspring) < len(population):
        if len(parents) > 1 and rng.random() < crossover_rate:
            parent_indices = cast(
                NDArray[np.intp],
                rng.choice(len(parents), size=2, replace=False),
            )

            first_index = cast(np.intp, parent_indices[0])
            second_index = cast(np.intp, parent_indices[1])

            child = _crossover(
                parents[int(first_index)],
                parents[int(second_index)],
                rng,
            )
        else:
            child = _clone(parents[int(rng.integers(len(parents)))])

        if mutation_intensity > 0 and mutation_rate > 0:
            _mutate(child, mutation_intensity, mutation_rate, rng)

        offspring.append(child)

    return offspring
