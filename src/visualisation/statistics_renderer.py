"""Render generation statistics independently of simulation execution."""

from collections.abc import Sequence
from itertools import pairwise
from math import isfinite
from typing import cast

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def render_statistics(
    generations: Sequence[int],
    average_fitness: Sequence[float],
    highest_fitness: Sequence[float],
    finished_agents: Sequence[int],
) -> Figure:
    """Render fitness and completion statistics for each generation.

    Args:
        generations: Generation numbers in increasing order.
        average_fitness: Mean agent fitness per generation.
        highest_fitness: Highest agent fitness per generation.
        finished_agents: Number of agents finishing each generation.

    Returns:
        Matplotlib figure containing three charts, without displaying it.

    Raises:
        ValueError: If the series are empty, inconsistent or invalid.
    """
    if not len(generations) or not (
        len(generations)
        == len(average_fitness)
        == len(highest_fitness)
        == len(finished_agents)
    ):
        raise ValueError("Statistics must contain equally sized, non-empty series.")

    if any(number < 0 for number in generations) or any(
        first >= second for first, second in pairwise(generations)
    ):
        raise ValueError("Generation numbers must be non-negative and increasing.")

    if not all(isfinite(value) for value in (*average_fitness, *highest_fitness)):
        raise ValueError("Fitness values must be finite.")

    if any(count < 0 for count in finished_agents):
        raise ValueError("Finished agent counts cannot be negative.")

    figure, axes = cast(
        tuple[Figure, Sequence[Axes]],
        plt.subplots(1, 3, figsize=(15, 5), layout="constrained"),
    )

    _ = figure.suptitle(  # pyright: ignore[reportUnknownMemberType]
        "Simulation Performance"
    )

    for axis, values, title, label in zip(
        axes,
        (average_fitness, highest_fitness, finished_agents),
        ("Average Fitness", "Highest Fitness", "Finished Agents"),
        ("Fitness", "Fitness", "Agents"),
        strict=True,
    ):
        _ = axis.plot(  # pyright: ignore[reportUnknownMemberType]
            generations, values, marker="o", markersize=3
        )
        _ = axis.set(title=title, xlabel="Generation", ylabel=label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)  # pyright: ignore[reportUnknownMemberType]

    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    _ = axes[2].set_ylim(bottom=0)

    return figure
